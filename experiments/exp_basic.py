"""Model selection and device setup."""

import torch

from model import FCR_Mamba


class Exp_Basic:
    model_dict = {"FCR_Mamba": FCR_Mamba, "TimesMamba": FCR_Mamba}

    def __init__(self, args):
        self.args = args
        if args.use_gpu:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Use --cpu for a small reference run.")
            self.device = torch.device(f"cuda:{args.device}")
        else:
            self.device = torch.device("cpu")
        print(f"Device: {self.device}", flush=True)
        self.model = self.model_dict[args.model].Model(args).to(self.device)
