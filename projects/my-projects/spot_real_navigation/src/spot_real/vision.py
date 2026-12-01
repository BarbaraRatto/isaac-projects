"""Real RGB-D -> frozen DINO/PCA -> original persistent robocentric grid."""
import cv2
import numpy as np
import torch
from .memory import EpisodeMap
from .perception import FrozenPCA, backproject


class Vision:
    def __init__(self, model_directory, pca_path, device='cuda:0'):
        from transformers import AutoImageProcessor, AutoModel
        self.device = torch.device(device)
        # Same preprocessing API as training, no implicit resize or crop.
        self.processor = AutoImageProcessor.from_pretrained(str(model_directory), local_files_only=True,
                                                            backend='torchvision')
        self.model = AutoModel.from_pretrained(str(model_directory), local_files_only=True).to(self.device)
        self.model.eval().requires_grad_(False)
        if self.model.config.hidden_size != 384 or self.model.config.patch_size != 14:
            raise ValueError('Expected DINOv2-small patch14')
        pca = FrozenPCA.load(pca_path)
        self.mean = torch.as_tensor(pca.mean, device=self.device)
        self.components = torch.as_tensor(pca.components, device=self.device)
        self.memory = EpisodeMap()

    @torch.inference_mode()
    def features(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Expected RGB uint8 HxWx3')
        square = cv2.resize(rgb, (518, 518), interpolation=cv2.INTER_LINEAR)
        pixels = self.processor(images=[square], return_tensors='pt', do_resize=False,
                                do_center_crop=False)['pixel_values'].to(self.device)
        raw = self.model(pixel_values=pixels).last_hidden_state[:, 1:, :]
        if raw.shape != (1, 1369, 384):
            raise ValueError('Unexpected DINO patch layout')
        return ((raw-self.mean)@self.components.T)[0].float().cpu().numpy()

    def update(self, rgb, depth, intrinsic, camera_position, camera_q, base_position,
               capture_time, self_centers, self_radius=.08):
        if depth.shape != rgb.shape[:2]:
            raise ValueError('RGB/depth must be aligned at the same resolution')
        features = self.features(rgb)
        patch, ids = backproject(depth, intrinsic, camera_position, camera_q, patches=True)
        dense, _ = backproject(depth, intrinsic, camera_position, camera_q, stride=4)
        def not_self(points):
            keep = np.ones(len(points), dtype=bool)
            for center in self_centers:
                keep &= np.sum((points-center)**2, axis=1) > self_radius**2
            return keep
        keep = not_self(patch)
        self.memory.update(patch[keep], features[ids[keep]], dense[not_self(dense)],
                           base_position, capture_time)

    def query(self, base_position, yaw, now):
        return self.memory.query(base_position, yaw, now)
