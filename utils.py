# -*- coding: utf-8 -*-
import numpy as np
from skimage.metrics import structural_similarity
from skimage.metrics import peak_signal_noise_ratio
from cil.plugins.astra import FBP, ProjectionOperator
from cil.framework import ImageGeometry, DataContainer, ImageData, AcquisitionGeometry


def psnr(image, ground_truth):
    data_range = np.max(ground_truth) - np.min(ground_truth)
    return peak_signal_noise_ratio(ground_truth, image, data_range=data_range)


def ssim(image, ground_truth):
    data_range = np.max(ground_truth) - np.min(ground_truth)
    return structural_similarity(image, ground_truth, data_range=data_range)

def build_grid(h, w):
    x = np.linspace(-1, 1, h, endpoint=True)
    y = np.linspace(-1, 1, w, endpoint=True)
    x, y = np.meshgrid(x, y, indexing='ij')  # (h, w)
    xy = np.stack([x, y], -1).reshape(-1, 2)  # (h*w, 2)
    return xy


def build_matrix(angle):
    angle_rad = np.deg2rad(angle)
    trans_mat = np.array(
        [
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad),  np.cos(angle_rad)]
        ]
    )
    return trans_mat.T


def build_ray(xy, angle, imaging_center):
    xy_shape = xy.shape
    angle_rad = np.deg2rad(angle)
    imaging_center = np.array(imaging_center).reshape(1, 2)  # [1, 2]
    trans_mat = np.array(
        [
            [np.cos(angle_rad), -np.sin(angle_rad)],
            [np.sin(angle_rad),  np.cos(angle_rad)],
        ]
    )
    xy = xy.reshape(-1, 2)  # (det_w*dis, 2)
    xy = (np.dot((xy - imaging_center), trans_mat.T) + imaging_center).reshape(xy_shape)
    return xy

def fan_beam_grid(dis, det_w, size_detector):
    # dis: the distance between source and detector
    # dis_w: the width of the detector
    # xy: [det_w, dis, 2]
    src_x, src_y = 0, -1
    y = np.linspace(-1, 1, num=int(dis/(size_detector/2)), endpoint=True).reshape(-1, 1)   # [dis, 1]
    x = np.zeros_like(y)    # [dis, 1]
    xy_temp = np.concatenate((x, y), axis=-1)  # [dis, 2]
    xy = np.zeros(shape=(det_w, int(dis/(size_detector/2)), 2))  # [det_w, dis, 2]
    # [det_w, ]
    angles = np.arctan(size_detector * np.linspace(-(det_w-1)/2, (det_w-1)/2, num=det_w, endpoint=True) / dis)
    src_vector = np.array([src_x, src_y]).reshape(1, 2)
    for i in range(det_w):
        trans_mat = np.array(
            [
                [np.cos(angles[i]), -np.sin(angles[i])],
                [np.sin(angles[i]),  np.cos(angles[i])]
            ]
        )
        # [dis, 2] @ [2, 2] -> [dis, 2]
        xy[i, :, :] = np.dot((xy_temp - src_vector), trans_mat.T) + src_vector
    return xy


def simulate_ring_artifacts(gt, response_range, defective_num, ideal_ratio):

    # acquisition parameters
    num_h, num_angles = 500, 360
    pro_angles = np.linspace(0, 360, num=num_angles, endpoint=False)
    size_detector = 2  # mm
    dist_src_center = 370  # mm
    dist_center_detector = 370  # mm

    # geometry
    ag = AcquisitionGeometry.create_Cone2D(source_position=[0, -dist_src_center],
                                           detector_position=[0, dist_center_detector]) \
        .set_panel(num_pixels=num_h, pixel_size=size_detector) \
        .set_angles(pro_angles)

    mag = (ag.dist_source_center + ag.dist_center_detector) / ag.dist_source_center

    ig = ImageGeometry(voxel_num_x=gt.shape[0], voxel_size_x=ag.pixel_size_h / mag,
                       voxel_num_y=gt.shape[1], voxel_size_y=ag.pixel_size_h / mag)

    pro_operator = ProjectionOperator(image_geometry=ig, acquisition_geometry=ag)
    fbp = FBP(image_geometry=ig, acquisition_geometry=ag)

    # projection data
    proj = pro_operator.direct(ImageData(gt, geometry=ig)).as_array()

    # nonideal detector
    a, b = 1 - response_range, 1 + response_range
    responses_m = a + (b - a) * np.random.rand(1, num_h)
    responses_m[:, np.random.choice(num_h, int(num_h * ideal_ratio), False)] = 1

    # defective detector
    defective_m = np.ones_like(responses_m)
    defective_m[:, np.random.choice([i for i in range(150, 225)], defective_num, replace=False)] = 0

    # forwad simulation
    photon_number = 1e7
    proj_noise = responses_m * photon_number * np.exp(-proj)
    proj_noise[proj_noise <= 0] = 1
    proj_noise = -np.log(proj_noise / photon_number)
    proj_noise = proj_noise * defective_m
    proj_noise = proj_noise + np.random.normal(0, 0.0001, proj.shape)

    img_noise = fbp(DataContainer(proj_noise)).as_array()

    return proj, proj_noise, img_noise, responses_m * defective_m, defective_m