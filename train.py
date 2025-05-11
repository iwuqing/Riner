# -*- coding: utf-8 -*-
import model
import torch
import numpy as np
import dataset
import SimpleITK as sitk
import tinycudann as tcnn
from tqdm import tqdm
from torch.utils import data
from torch.optim import lr_scheduler


def train(config, index):

    # data's path and paramters
    # -----------------------
    in_path = config["file"]["in_dir"]
    proj_path = '{}/proj_noise.nii'.format(in_path)
    mask = sitk.GetArrayFromImage(sitk.ReadImage('{}/mask.nii'.format(in_path)))[index]
    h, w, size_detector = config["file"]["h"], config["file"]["w"], config["file"]["size_detector"]
    d1, d2 = config["file"]["d1"], config["file"]["d2"]
    dis = d1 + d2
    num_angle, num_det = sitk.GetArrayFromImage(sitk.ReadImage(proj_path))[index].shape

    # training hyper-parameters
    # -----------------------
    lr = config["train"]["lr"]
    lam = config["train"]["lam"]
    gpu = config["train"]["gpu"]
    epoch = config["train"]["epoch"]
    save_epoch = config["train"]["save_epoch"]
    lr_decay_epoch = config["train"]["lr_decay_epoch"]
    lr_decay_coefficient = config["train"]["lr_decay_coefficient"]
    batch_size = config["train"]["batch_size"]
    num_sample_ray = config["train"]["num_sample_ray"]
    device = torch.device('cuda:{}'.format(str(gpu) if torch.cuda.is_available() else 'cpu'))

    # model
    # -----------------------
    dc_loss = torch.nn.L1Loss().to(device)
    network = tcnn.NetworkWithInputEncoding(n_input_dims=2, n_output_dims=1,
                                            encoding_config=config["encoding"],
                                            network_config=config["network"]).to(device)
    optimizer = torch.optim.Adam(params=network.parameters(), lr=lr)
    scheduler = lr_scheduler.StepLR(optimizer, step_size=lr_decay_epoch, gamma=lr_decay_coefficient)

    c_m_init = np.ones(shape=(num_det, ))
    b_m_init = np.ones(shape=(num_det, ))
    est_model = model.response_estimator(c_m=c_m_init, b_m=b_m_init, c_m_train=True, b_m_train=True).to(device)
    optimizer_est = torch.optim.Adam(
        [{'params': est_model.c_m, 'lr': lr},
         {'params': est_model.b_m, 'lr': lr*2}])

    # data loader
    # -----------------------
    train_loader = data.DataLoader(
        dataset=dataset.TrainData(dis=dis, src_dis=d1, det_dis=d2, pro_path=proj_path,
                                  imaging_center=[0, 0],
                                  num_sample=num_sample_ray, size_detector=size_detector, index=index),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = data.DataLoader(dataset=dataset.TestData(h=dis, w=dis),
                                  batch_size=1, shuffle=False)


    # optimization & reconstruction
    # -----------------------
    loop_tqdm = tqdm(range(epoch), leave=False)
    for e in loop_tqdm:
        network.train()
        loss_log = 0
        for i, (det_id, ray, proj) in enumerate(train_loader):
            ray = ray.to(device).float().view(-1, 2)   # (batch_size*num_sample_ray*2*SOD, 2)
            proj = proj.to(device).float()  # (batch_size, num_sample_ray)
            c_m_pre, b_m_pre = est_model(det_id)  # (batch_size, num_sample_ray)
            # (batch_size*num_sample_ray*2*SOD)
            intensity_pre = network(ray).view(-1, num_sample_ray,  int(dis/(size_detector/2))).float()
            # forward model
            proj_pre = torch.sum(intensity_pre, dim=2) - torch.log(c_m_pre)  # (batch_size, num_sample_ray)
            # calculate loss
            loss = dc_loss(proj_pre*b_m_pre, b_m_pre*proj.to(proj_pre.dtype)) - lam*torch.sum(b_m_pre**2)
            # backward
            optimizer.zero_grad()
            optimizer_est.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer_est.step()
            loss_log = loss_log + loss.item()
        scheduler.step()
        loop_tqdm.set_postfix(lr=scheduler.get_last_lr()[0], loss=loss_log / len(train_loader))

        # model save & reconstruction
        if (e + 1) % save_epoch == 0:
            kx, ky = int((dis - h)/2), int((dis - w)/2)
            with torch.no_grad():
                for i, (xy) in enumerate(test_loader):
                    xy = xy.to(device).float().view(-1, 2)  # (h*w, 2)
                    img_pre = network(xy).view(dis, dis)
                    img_pre = img_pre.float().cpu().detach().numpy()[kx:kx + h, ky:ky + w]
                    img_pre = np.rot90(img_pre, k=-1) * mask

                    c_m_pre_out = est_model.c_m.view(-1, ).float().cpu().detach().numpy()
                    b_m_pre_out = torch.sigmoid(est_model.b_m).view(-1, ).float().cpu().detach().numpy()

    return img_pre, c_m_pre_out, b_m_pre_out