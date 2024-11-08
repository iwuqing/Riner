# -*- coding: utf-8 -*-
import utils
import numpy as np
import SimpleITK as sitk
from torch.utils import data


class TrainData(data.Dataset):
    def __init__(self, dis, src_dis, det_dis, imaging_center, pro_path, def_path, num_sample, size_detector, index):
        self.proj = sitk.GetArrayFromImage(sitk.ReadImage(pro_path))[index]  # [num_pro, det_w]
        self.def_mask = sitk.GetArrayFromImage(sitk.ReadImage(def_path))[index]  # [num_pro, det_w]
        self.dis, self.src_dis, self.det_dis, self.size_detector = dis, src_dis, det_dis, size_detector
        self.imaging_center = imaging_center
        self.num_angle, self.det_w = self.proj.shape
        self.num_sample = num_sample
        self.angles = np.linspace(0, 360, num=self.num_angle, endpoint=False)  # [num_pro, ]
        self.trans_mat = [utils.build_matrix(ang) for ang in self.angles]     # [num_pro, 2, 2]
        # [det_w, dis, 2]
        self.ray = utils.fan_beam_grid(dis=self.dis, det_w=self.det_w, size_detector=size_detector)

    def __len__(self):
        return len(self.angles)


    def __getitem__(self, item):
        ang = self.angles[item]
        proj = self.proj[item].reshape(-1, )    # [det_w, ]
        def_mask = self.def_mask.reshape(-1, )    # [det_w, ]
        # sample
        sample_indices = np.random.randint(0, len(proj), size=self.num_sample)
        ray_sample = self.ray[sample_indices]     # (num_sample_ray, dis, 2)
        proj_sample = proj[sample_indices]     # (num_sample_ray, )
        def_mask_sample = def_mask[sample_indices]     # (num_sample_ray, )
        ray_sample = utils.build_ray(xy=ray_sample, angle=ang, imaging_center=self.imaging_center)
        # return
        return sample_indices, ray_sample, proj_sample, def_mask_sample



class TestData(data.Dataset):
    def __init__(self, h, w):
        self.rays = utils.build_grid(h=h, w=w)

    def __len__(self):
        return 1

    def __getitem__(self, item):
        ray = self.rays  # (h*w, 2)
        return ray