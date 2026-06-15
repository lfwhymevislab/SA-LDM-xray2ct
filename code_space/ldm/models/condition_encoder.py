import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from ldm.modules.xray_encoder.multi_view_encoder import MultiViewEncoder
from ldm.modules.view_fusion.view_aggregation import ViewPointsAggregation


def index_2d(feat, uv):
    uv = uv.unsqueeze(2)
    feat = feat.transpose(2, 3)
    samples = torch.nn.functional.grid_sample(feat, uv, align_corners=True)
    return samples[:, :, :, 0]


class XrayCondition(pl.LightningModule):
    def __init__(
        self,
        Xrayencoder_config,
        aggregation_config,
        latent_res,
        ckpt_path=None,
        image_key="xray",
        points_key="proj_points",
        ignore_keys=None,
        monitor=None,
        scheduler_config=None,
        sane_index_shape=False,
        combine="view_agg",
        use_view_feature=True,
        use_ema=False,
        use_global_feature=False,
        use_xray_encoder_type="multi_view",
        use_global_axies_process=False,
        use_cvim=False,
        num_ema=1,
        use_aggregation_ablation=False,
    ):
        super().__init__()
        ignore_keys = ignore_keys or []
        self.image_key = image_key
        self.points_key = points_key
        self.latent_res = latent_res
        self.combine = combine
        self.use_view_feature = use_view_feature
        self.use_xray_encoder_type = use_xray_encoder_type

        if use_xray_encoder_type != "multi_view":
            raise ValueError("The release condition path keeps only use_xray_encoder_type='multi_view'.")
        if combine != "view_agg":
            raise ValueError("The release condition path keeps only combine='view_agg'.")
        if not use_view_feature:
            raise ValueError("The release condition path requires use_view_feature=True.")
        if use_global_axies_process:
            raise ValueError("The release condition path does not include global-axis fusion.")
        if use_global_feature:
            raise ValueError("The release condition path does not include implicit global features.")
        if use_aggregation_ablation:
            raise ValueError("The release condition path does not include aggregation ablation modules.")

        if Xrayencoder_config is None:
            Xrayencoder_config = dict(
                n_view=2,
                in_channels=1,
                init_channels=64,
                out_channels=64,
                final_out_channels=128,
                drop_out=0.0,
                use_unet_type="ema",
            )

        self.image_feature_extractor = MultiViewEncoder(**Xrayencoder_config)
        self.view_aggregator = ViewPointsAggregation(**aggregation_config)
        if monitor is not None:
            self.monitor = monitor
        self.scheduler_config = scheduler_config

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)

    def init_from_ckpt(self, path, ignore_keys=None):
        ignore_keys = ignore_keys or []
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print(f"Deleting key {k} from state_dict.")
                    del sd[k]
        missing, unexpected = self.load_state_dict(sd, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if missing:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def encode(self, x):
        projs = x["proj"]
        proj_points = x["proj_points"]
        b, m, _, _, _ = projs.shape

        proj_feats, _global_feat = self.image_feature_extractor(projs)
        proj_feats = list(proj_feats) if isinstance(proj_feats, tuple) else [proj_feats]
        for i, proj_feat in enumerate(proj_feats):
            _, c, w, h = proj_feat.shape
            proj_feats[i] = proj_feat.reshape(b, m, c, w, h).contiguous()

        points_feats = self.forward_points(proj_feats, proj_points)
        agg_points_feature = self.view_aggregator(x["c_view_feature"], points_feats)
        local_features = agg_points_feature.permute(0, 2, 1)
        local_cond = local_features.reshape(b, -1, self.latent_res, self.latent_res, self.latent_res)
        return {"local_cond": local_cond}

    def forward_points(self, proj_feats, projs_points):
        n_view = proj_feats[0].shape[1]
        p_list = []
        for i in range(n_view):
            f_list = []
            for proj_f in proj_feats:
                feat = proj_f[:, i, ...]
                p = projs_points[:, i, ...]
                f_list.append(index_2d(feat, p))
            p_list.append(torch.cat(f_list, dim=1))

        p_feats = torch.stack(p_list, dim=-1)
        return p_feats.permute(0, 3, 2, 1)

    def forward(self, x):
        return self.encode(x)
