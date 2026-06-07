import math
from collections import namedtuple

import numpy as np
import pandas as pd

Reward = namedtuple('Reward', ('total', 'long', 'short'))

EPS = 1e-20


class DataGenerator():
    def __init__(self,
                 assets_data,
                 rtns_data,
                 market_data,
                 in_features,
                 val_idx,
                 test_idx,
                 batch_size,
                 val_mode=False,
                 test_mode=False,
                 max_steps=12,
                 norm_type='div-last',
                 window_len=20,
                 trade_len=7,
                 mode='train',
                 allow_short=True,
                 test_start_idx=None,
                 ):

        self.assets_features = in_features[0]
        self.market_features = in_features[1]
        self.val_idx = val_idx
        self.test_idx = test_idx
        self.test_start_idx = test_start_idx  # Custom test start position
        self.batch_size = batch_size
        self.val_mode = val_mode
        self.test_mode = test_mode
        self.max_steps = max_steps
        self.norm_type = norm_type
        self.window_len = window_len
        self.trade_len = trade_len
        self.mode = mode
        self.allow_short = allow_short

        self.__org_assets_data = assets_data.copy()[:, :, :in_features[0]]
        self.__ror_data = rtns_data
        # ==== input type ====
        self.__assets_data = self.__org_assets_data.copy()

        if allow_short:
            self.__org_market_data = market_data[:, :in_features[1]]
            self.__market_data = self.__org_market_data.copy()

        self.train_set_len = self.val_idx - 2 * self.trade_len - window_len + 1

        self.order_set = np.arange(5 * (self.window_len + 1) - 1, self.val_idx - 6 * trade_len)
        self.tmp_order = np.array([])

        # ==== Sample ====
        self.__sample_p = np.arange(1, len(self.order_set) + 1) / len(self.order_set)
        self.__sample_p = self.__sample_p / sum(self.__sample_p)

        self.step_cnt = 0

    def _step(self):

        if self.test_mode:
            if self.cursor + self.trade_len >= self.__assets_data.shape[1] - 1:
                return None, None, None, None, None, None, None, True
        obs, market_obs, future_return, past_return = self._get_data()
        obs_masks, future_return_masks = self._get_masks(obs, future_return)
        trade_masks = np.logical_or(obs_masks, future_return_masks)
        obs = self._fillna(obs, obs_masks)
        obs_normed = self.__normalize_assets(obs, obs_masks)
        if self.allow_short:
            market_obs_normed = self.__normalize_market(market_obs)
        else:
            market_obs_normed = None

        future_ror = np.prod((future_return + 1), axis=-1)
        future_ror[future_return_masks] = 0.
        future_p = self.__get_p(future_return)

        assert not np.isnan(obs + obs_normed).any()

        self.cursor += self.trade_len
        if self.val_mode:
            done = (self.cursor >= self.test_idx)
        elif self.test_mode:
            done = (self.cursor >= self.__assets_data.shape[1] - 1)
        else:
            done = ((self.cursor >= self.val_idx).any() or (self.step_cnt >= self.max_steps))
        self.step_cnt += 1

        obs, obs_normed = obs.astype(np.float32), obs_normed.astype(np.float32)
        if self.allow_short:
            market_obs = market_obs.astype(np.float32)
            market_obs_normed = market_obs_normed.astype(np.float32)
        future_ror = future_ror.astype(np.float32)
        future_p = future_p.astype(np.float32)

        return obs, obs_normed, market_obs, market_obs_normed, future_ror, future_p, trade_masks, done

    def reset(self, start_point=None):
        """
        :param start_point:
        :return: obs:(batch, num_assets, window_len, in_features)
        """
        self.step_cnt = 1
        if start_point is not None:
            self.cursor = np.array([start_point])
        elif self.val_mode:
            self.cursor = np.array([self.val_idx])
        elif self.test_mode:
            # Use custom test_start_idx if provided, otherwise use test_idx
            if self.test_start_idx is not None:
                self.cursor = np.array([self.test_start_idx])
            else:
                self.cursor = np.array([self.test_idx])
        else:
            if len(self.tmp_order) == 0:
                self.tmp_order = np.random.permutation(self.order_set).copy()
            self.cursor = self.tmp_order[:min(self.batch_size, len(self.tmp_order))]
            self.tmp_order = self.tmp_order[min(self.batch_size, len(self.tmp_order)):]

        obs, market_obs, future_return, past_return = self._get_data()
        obs_masks, future_return_masks = self._get_masks(obs, future_return)
        trade_masks = np.logical_or(obs_masks, future_return_masks)
        obs = self._fillna(obs, obs_masks)

        future_ror = np.prod((future_return + 1), axis=-1)
        future_ror[future_return_masks] = 0.
        obs_normed = self.__normalize_assets(obs, obs_masks)
        if self.allow_short:
            market_obs_normed = self.__normalize_market(market_obs)
        else:
            market_obs_normed = None

        self.cursor += self.trade_len
        if self.val_mode:
            done = (self.cursor >= self.test_idx + 1)
        elif self.test_mode:
            done = (self.cursor >= self.__assets_data.shape[1])
        else:
            done = (self.cursor >= self.val_idx).any()
        assert not np.isnan(obs + obs_normed).any()

        obs, obs_normed = obs.astype(np.float32), obs_normed.astype(np.float32)
        if self.allow_short:
            market_obs = market_obs.astype(np.float32)
            market_obs_normed = market_obs_normed.astype(np.float32)
        future_ror = future_ror.astype(np.float32)

        return obs, obs_normed, market_obs, market_obs_normed, future_ror, trade_masks, done

    def _get_data(self):

        raw_states = np.zeros(
            (len(self.cursor), self.__assets_data.shape[0], (self.window_len + 1) * 5, self.assets_features))
        assets_states = np.zeros((len(self.cursor), self.__assets_data.shape[0], self.window_len, self.assets_features))
        if self.allow_short:
            market_states = np.zeros((len(self.cursor), self.window_len, self.market_features))
        else:
            market_states = None
        future_return = np.zeros((len(self.cursor), self.__assets_data.shape[0], self.trade_len))
        past_return = np.zeros((len(self.cursor), self.__assets_data.shape[0], self.window_len))
        for i, idx in enumerate(self.cursor):
            raw_states[i] = self.__assets_data[:, idx - (self.window_len + 1) * 5 + 1:idx + 1].copy()
            tmp_states = raw_states.reshape(raw_states.shape[0], raw_states.shape[1], self.window_len + 1, 5, -1)

            # Feature 0: Price return = Close[t] / Close[t-1]
            assets_states[i, :, :, 0] = tmp_states[i, :, 1:, -1, 3] / tmp_states[i, :, :-1, -1, 3]

            # Feature 1: Normalized high = max(High[5days]) / Close
            assets_states[i, :, :, 1] = np.nanmax(tmp_states[i, :, 1:, :, 1], axis=-1) / tmp_states[i, :, 1:, -1, 3]

            # Feature 2: Normalized low = min(Low[5days]) / Close
            assets_states[i, :, :, 2] = np.nanmin(tmp_states[i, :, 1:, :, 2], axis=-1) / tmp_states[i, :, 1:, -1, 3]

            # Feature 3: Total volume (log1p sum over 5 days)
            volume_sum = np.nansum(tmp_states[i, :, 1:, :, 4], axis=-1)
            assets_states[i, :, :, 3] = np.log1p(np.clip(volume_sum, a_min=0., a_max=None))

            # Feature 4: Average volume (log1p mean over 5 days)
            volume_mean = np.nanmean(tmp_states[i, :, 1:, :, 4], axis=-1)
            assets_states[i, :, :, 4] = np.log1p(np.clip(volume_mean, a_min=0., a_max=None))

            # Feature 5: Other indicator (if exists)
            if tmp_states.shape[-1] == 6:
                assets_states[i, :, :, 5] = np.nanmean(tmp_states[i, :, 1:, :, 5], axis=-1)
            if self.allow_short:
                tmp_states = self.__market_data[idx - (self.window_len) * 5 + 1:idx + 1].reshape(self.window_len, 5, -1)
                market_states[i] = np.mean(tmp_states, axis=1)
            future_return[i] = self.__ror_data[:, idx + 1:min(idx + 1 + self.trade_len, self.__ror_data.shape[-1])]
            past_return[i] = self.__ror_data[:, idx - self.window_len + 1:idx + 1]

        return assets_states, market_states, future_return, past_return

    def _fillna(self, obs, masks):
        """
        :param obs: (batch, num_assets, window_len, features)
        :param masks: bool
        :return:
        """
        obs[masks] = 0.

        in_nan_assets = np.argwhere(np.isnan(np.sum(obs.reshape(obs.shape[0], obs.shape[1], -1), axis=-1)))
        for idx in in_nan_assets:
            tmp_df = pd.DataFrame(obs[idx[0], idx[1]])
            tmp_df = tmp_df.fillna(method='bfill')
            obs[idx[0], idx[1]] = tmp_df.values

        assert not np.isnan(obs).any(), 'still have nan not been filled'
        return obs

    def _get_masks(self, obs_states, future_ror):
        """
        :param obs_states:
        :param future_ror:
        :return:
        """
        obs_masks = np.isnan(obs_states[:, :, -1, 0])
        future_return_masks = np.isnan(np.sum(future_ror, axis=-1))
        return obs_masks, future_return_masks

    def __normalize_assets(self, inputs, masks):
        if self.norm_type == 'standard':
            x_mean = np.mean(inputs, axis=-2, keepdims=True)
            x_std = np.std(inputs, axis=-2, keepdims=True)
            normed = (inputs - x_mean) / (x_std + EPS)
        elif self.norm_type == 'min-max':
            x_max = np.max(inputs, axis=-2, keepdims=True)
            x_min = np.min(inputs, axis=-2, keepdims=True)
            normed = (inputs - x_min) / (x_max - x_min + EPS)
        elif self.norm_type == 'div-last':
            inputs[np.logical_not(masks)] = inputs[np.logical_not(masks)] / inputs[np.logical_not(masks)][:, -1:, :]
            normed = inputs
        else:
            raise NotImplementedError

        return normed

    def __normalize_market(self, inputs):
        """
        :param inputs:
        :return:
        """

        # standarlize
        normed = (inputs - inputs.mean(axis=-2, keepdims=True)) / (inputs.std(axis=-2, keepdims=True))

        return normed

    def __get_p(self, future_return):
        """
        :param future_return:
        :return:
        """
        rate_up = np.clip(future_return, 0., math.inf).reshape(future_return.shape[0], -1)
        rate_down = np.clip(future_return, -math.inf, 0.).reshape(future_return.shape[0], -1)
        future_p = np.nansum(rate_up, axis=-1) / (np.nansum(rate_up, axis=-1) + np.abs(np.nansum(rate_down, axis=-1)))
        return future_p

    def eval(self):
        self.val_mode = True
        self.test_mode = False

    def test(self):
        self.test_mode = True
        self.val_mode = False

    def train(self):
        self.test_mode = False
        self.val_mode = False


class PortfolioSim(object):
    def __init__(self, num_assets, fee, time_cost, allow_short=True):
        self.num_assets = num_assets
        self.fee = fee
        self.time_costs = time_cost
        self.allow_short = allow_short

    def _step(self, w0, ror, p):
        """
        A2M-modified step function with explicit cash dimension support.

        :param w0: (batch, num_assets+1) for long-only, (batch, 2*num_assets) for long-short
                   For A2M long-only: [w_stock1, ..., w_stockN, w_cash]
        :param ror: (batch, num_assets) - stock returns only
        :param p: (batch,) - long/short allocation parameter (unused in long-only)
        :return: reward, info, done
        """
        assert (p >= 0.0).all() and (p <= 1.0).all()
        dw0 = self.w
        dv0 = self.v
        dcash0 = self.cash
        dstock0 = self.stock

        if self.allow_short:
            # === short ===
            dv0_short = dv0 * (1 - p)
            dv0_short_after_sale = dv0_short * (1 - self.fee)
            dv0_long = (dv0 * p + dv0_short_after_sale)
            dw0_long = dw0 * \
                       ((dv0 * p) / dv0_long)[..., None]

            dw0_long_sale = np.clip((dw0_long - w0[:, :self.num_assets]), 0., 1.)
            mu0_long = dw0_long_sale.sum(axis=-1) * self.fee

            dw1 = (ror * w0[:, :self.num_assets]) / np.sum(ror * w0[:, :self.num_assets], axis=-1, keepdims=True)

            LongPosition_value = dv0_long * (1 - mu0_long) * (np.sum(ror * w0[:, :self.num_assets], axis=-1))
            ShortPosition_value = dv0_short * (np.sum(ror * w0[:, self.num_assets:], axis=-1))

            LongPosition_gain = LongPosition_value - dv0_long
            ShortPosition_gain = dv0_short - ShortPosition_value

            LongPosition_return = LongPosition_gain / (dv0_long + EPS)
            ShortPosition_return = ShortPosition_gain / (dv0_short + EPS)

            dv1 = LongPosition_value - (ShortPosition_value) / (1 - self.fee) \
                  + dv0_short

            rate_of_return = dv1 / dv0 - 1
            rate_of_return = rate_of_return - self.time_costs
            cash_value = 0.
            stocks_value = dv1

        # === only long (A2M with explicit cash) ===
        else:
            batch_size = w0.shape[0]

            # Extract stock and cash weights from (batch, N+1)
            w0_stocks = w0[:, :self.num_assets]  # [batch, N]
            w0_cash = w0[:, self.num_assets:self.num_assets+1]  # [batch, 1]

            # Previous weights (drifted from last period)
            dw0_stocks = dw0[:, :self.num_assets]  # [batch, N]
            dw0_cash = dw0[:, self.num_assets:self.num_assets+1]  # [batch, 1]

            # === Transaction Cost (A2M paper: excludes cash, i=1 to N) ===
            # c_t = mu * sum_i |w_{t,i} - w'_{t-1,i}|
            weight_changes_stocks = np.abs(w0_stocks - dw0_stocks)  # [batch, N]
            mu0_long = self.fee * np.sum(weight_changes_stocks, axis=-1)  # [batch]

            # === Price Relative Vector (stock order first, cash last) ===
            # ror_with_cash: [r1, r2, ..., rN, 1.0]
            ror_with_cash = np.concatenate([
                ror,                                  # Stock returns [batch, N]
                np.ones((batch_size, 1))              # Cash price relative = 1.0
            ], axis=1)  # [batch, N+1]

            # === Portfolio Gross Return (before transaction costs) ===
            # R_gross = sum_i(w_i * y_i) = sum_i(w_stock_i * r_i) + w_cash * 1.0
            portfolio_gross_return = np.sum(w0 * ror_with_cash, axis=-1)  # [batch]

            # === Portfolio Net Return (after transaction costs) ===
            # R_net = R_gross * (1 - c_t)
            portfolio_net_return = portfolio_gross_return * (1 - mu0_long)  # [batch]

            # === New Portfolio Value ===
            dv1 = dv0 * portfolio_net_return  # [batch]

            # === Drifted Weights (for next period) ===
            # w'_{t+1,i} = (w_{t,i} * y_{t+1,i}) / R_gross
            dw1 = (w0 * ror_with_cash) / (portfolio_gross_return[:, None] + EPS)  # [batch, N+1]

            # === Rate of Return ===
            rate_of_return = portfolio_net_return - 1.0  # [batch]
            rate_of_return = rate_of_return - self.time_costs

            # === Long Position Return (for compatibility) ===
            LongPosition_gain = dv1 - dv0
            LongPosition_return = LongPosition_gain / (dv0 + EPS)

            # === Cash and Stock Values ===
            cash_value = dv1 * dw1[:, self.num_assets]  # Cash portion of portfolio
            stocks_value = dv1 - cash_value  # Stock portion of portfolio

        # === reward ===
        r_total = rate_of_return.astype(np.float32)
        r_long = LongPosition_return.astype(np.float32)

        if self.allow_short:
            r_short = ShortPosition_return.astype(np.float32)
        else:
            r_short = None

        reward = Reward(r_total, r_long, r_short)

        self.v = dv1
        self.w = dw1
        self.cash = cash_value
        self.stock = stocks_value

        market_avg_return = np.sum(ror, axis=-1) / \
                            (np.sum(ror > 0, axis=-1) + EPS)

        market_avg_return = (market_avg_return - 1).astype(np.float32)

        done = (dv1 == 0).any()
        info = {
            'rate_of_return': rate_of_return,
            'reward': reward,
            'total_value': dv1,
            'market_avg_return': market_avg_return,
            'weights': w0,
            'p': p,
            'market_fluctuation': ror,

        }
        self.inofs.append(info)
        return reward, info, done

    def reset(self, batch_num):
        """
        Reset portfolio state with explicit cash dimension for A2M.

        For long-only (A2M): Initialize with (batch, N+1) shape
        For long-short: Keep original (batch, N) shape
        """
        self.inofs = []

        if self.allow_short:
            # Long-short mode: (batch, N)
            self.w = np.repeat(np.array([0.] * self.num_assets)[None, ...], repeats=batch_num, axis=0)
        else:
            # Long-only (A2M) mode: (batch, N+1) with initial cash allocation
            # Initialize: 10% cash, 90% equally distributed in stocks
            w_init = np.zeros((batch_num, self.num_assets + 1))
            w_init[:, :self.num_assets] = 0.9 / self.num_assets  # 90% in stocks
            w_init[:, self.num_assets] = 0.1  # 10% in cash
            self.w = w_init

        self.v = np.array([1.] * batch_num)
        self.cash = np.array([1.] * batch_num)
        self.stock = np.zeros((batch_num, self.num_assets))


class PortfolioEnv(object):
    def __init__(self,
                 assets_data,
                 market_data,
                 rtns_data,
                 in_features,
                 val_idx,
                 test_idx,
                 batch_size,
                 fee=0.001,
                 time_cost=0.0,
                 window_len=20,
                 trade_len=5,
                 max_steps=20,
                 norm_type='div-last',
                 is_norm=True,
                 allow_short=True,
                 mode='train',
                 assets_name=None,
                 test_start_idx=None,
                 track_baseline=False,
                 ):

        self.window_len = window_len
        self.num_assets = rtns_data.shape[0]
        self.trade_len = trade_len
        self.val_mode = False
        self.test_mode = False
        self.is_norm = is_norm
        self.val_idx = val_idx
        self.test_idx = test_idx
        self.test_start_idx = test_start_idx
        self.allow_short = allow_short
        self.mode = mode
        self.track_baseline = track_baseline

        self.src = DataGenerator(assets_data=assets_data, rtns_data=rtns_data, market_data=market_data,
                                 in_features=in_features, val_idx=val_idx, test_idx=test_idx,
                                 batch_size=batch_size, max_steps=max_steps, norm_type=norm_type,
                                 window_len=window_len, trade_len=trade_len, mode=mode, allow_short=allow_short,
                                 test_start_idx=test_start_idx)

        self.sim = PortfolioSim(num_assets=self.num_assets, fee=fee, time_cost=time_cost, allow_short=allow_short)
        self.baseline_sim = None
        if self.track_baseline:
            self.baseline_sim = PortfolioSim(num_assets=self.num_assets, fee=fee, time_cost=time_cost,
                                             allow_short=allow_short)

    def step(self, action, p=None, simulation=False, baseline_action=None, baseline_p=None):
        """
        Modified for A2M: p (rho) is now optional and defaults to None for long-only mode.
        """
        weights = action
        if simulation:
            raise NotImplementedError
        else:
            obs, obs_normed, market_obs, market_obs_normed, future_ror, future_p, trade_masks, done1 = self.src._step()

        ror = self.ror

        # For long-only mode (A2M), p defaults to None
        if p is None and not self.allow_short:
            p = np.ones(weights.shape[0])  # Dummy p for long-only

        rewards, info, done2 = self.sim._step(weights, ror, p)

        baseline_done = False
        if baseline_action is not None:
            if not self.track_baseline or self.baseline_sim is None:
                raise RuntimeError('Baseline tracking is not enabled in this environment instance.')
            if baseline_p is None:
                if self.allow_short:
                    if p is None:
                        raise ValueError('baseline_p must be provided when allow_short=True and p is None.')
                    baseline_p = p
                else:
                    baseline_p = np.ones(baseline_action.shape[0])
            baseline_rewards, baseline_info, baseline_done = self.baseline_sim._step(baseline_action, ror, baseline_p)
            info['baseline'] = baseline_info
        else:
            baseline_rewards = None

        done_flag = done1 or done2.any() or baseline_done

        self.ror = future_ror
        if self.is_norm:
            # For A2M long-only: return only obs_normed (no market_obs needed)
            if not self.allow_short:
                return obs_normed, rewards, future_p, trade_masks, done_flag, info
            else:
                return [obs_normed, market_obs_normed], rewards, future_p, trade_masks, done_flag, info
        else:
            if not self.allow_short:
                return obs, rewards, future_p, trade_masks, done_flag, info
            else:
                return [obs, market_obs], rewards, future_p, trade_masks, done_flag, info

    def reset(self):
        self.infos = []
        obs, obs_normed, market_obs, market_obs_normed, future_ror, trade_masks, done = self.src.reset()
        self.sim.reset(obs.shape[0])
        if self.track_baseline and self.baseline_sim is not None:
            self.baseline_sim.reset(obs.shape[0])
        self.ror = future_ror
        if self.is_norm:
            # For A2M long-only: return only obs_normed
            if not self.allow_short:
                return obs_normed, trade_masks
            else:
                return [obs_normed, market_obs_normed], trade_masks
        else:
            if not self.allow_short:
                return obs, trade_masks
            else:
                return [obs, market_obs], trade_masks

    def set_eval(self):
        self.src.eval()

    def set_test(self):
        self.src.test()

    def set_train(self):
        self.src.train()
