import json

import torch


def parse_config(config_path):
    """
    Parse JSON configuration file and return a config object.

    Args:
        config_path: Path to JSON configuration file
    Returns:
        Config object with attributes from JSON
    """
    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    # Create simple config object
    class Config:
        pass

    config = Config()
    for key, value in config_dict.items():
        if not key.startswith('comment'):  # Skip comment fields
            setattr(config, key, value)

    # Set device
    if hasattr(config, 'device'):
        if 'cuda' in config.device and torch.cuda.is_available():
            config.device = torch.device(config.device)
        else:
            config.device = torch.device('cpu')
    else:
        config.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    return config


class ConfigParser(object):
    def __init__(self, options):
        for i, j in options.items():
            if isinstance(j, dict):
                for k, v in j.items():
                    setattr(self, k, v)
            else:
                setattr(self, i, j)
        self._device()

    def update(self, args):
        for args_k in args.__dict__:
            if getattr(args, args_k) is not None:
                setattr(self, args_k, getattr(args, args_k))
        if self.trade_mode == 'D':
            self.trade_len = 1
        elif self.trade_mode == 'W':
            self.trade_len = 5
        elif self.trade_mode == 'M':
            self.trade_len = 21
        else:
            raise ValueError
        self._device()

    def _device(self):
        if self.use_gpu and torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')

    def save(self, save_dir):
        dic = self.__dict__
        dic['device'] = 'cuda' if dic['device'] == torch.device('cuda') else 'cpu'
        js = json.dumps(dic)
        with open(save_dir, 'w') as f:
            f.write(js)
