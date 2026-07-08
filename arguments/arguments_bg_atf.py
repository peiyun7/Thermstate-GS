from argparse import ArgumentParser, Namespace
import sys
import os


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none: bool = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]

            value = value if not fill_none else None
            value_type = type(value)

            if shorthand:
                if value_type == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=value_type)
            else:
                if value_type == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=value_type)

    def extract(self, args):
        group = GroupParams()
        for arg_name, arg_value in vars(args).items():
            if arg_name in vars(self) or ("_" + arg_name) in vars(self):
                setattr(group, arg_name, arg_value)
        return group


class ModelParamsBG(ParamGroup):
    def __init__(self, parser, sentinel: bool = False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.load2gpu_on_the_fly = False
        self.is_blender = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParamsBG(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = True
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParamsBG(ParamGroup):
    def __init__(self, parser):
        # baseline optimization
        self.iterations = 30_000
        self.warm_up = 0
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.TCM_lr_max_steps = 30_000
        self.ATF_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.001
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002

        # BG-ATF branch
        self.use_bg_atf = 1
        self.bg_atf_start_iter = 3000
        self.bg_atf_alpha = 0.2
        self.bg_atf_gate_hidden = 16
        self.bg_atf_band_ksize = 5
        self.bg_atf_band_blur_iters = 0
        self.bg_atf_coord_mode = "auto"

        # BG-ATF losses
        self.bg_atf_lambda_gate = 0.005
        self.bg_atf_lambda_outside = 0.01

        # BG-ATF optimizer schedule
        self.bg_atf_lr = 0.0005
        self.bg_atf_lr_final = 0.00005
        self.bg_atf_lr_delay_mult = 1.0
        self.bg_atf_lr_max_steps = 30_000

        # TCM policy inside the new training script
        # default: after BG-ATF starts, stop using TCM.
        # pass --bg_use_tcm_after_start if you want to keep TCM active.
        self.bg_use_tcm_after_start = False

        # logging helpers
        self.bg_log_interval = 50
        super().__init__(parser, "Optimization Parameters")


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
    except FileNotFoundError:
        print("Config file not found at", getattr(args_cmdline, "model_path", None))

    args_cfgfile = eval(cfgfile_string)
    merged_dict = vars(args_cfgfile).copy()
    for key, value in vars(args_cmdline).items():
        if value is not None:
            merged_dict[key] = value
    return Namespace(**merged_dict)
