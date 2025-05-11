# -*- coding: utf-8 -*-
import train
import numpy as np
import SimpleITK as sitk
import commentjson as json


if __name__ == '__main__':

    # load config
    # -----------------------
    config_path = "./config.json"
    with open(config_path) as config_file:
        config = json.load(config_file)

    img_all = np.zeros(shape=(10, config["file"]["h"], config["file"]["w"]), dtype=np.float32)
    response_all = []
    mask_all = []
    out_path = 'out'

    for i in range(10):
        img_pre, response_pre, mask_pre = train.train(config, index=i)
        img_all[i] = img_pre
        response_all.append(response_pre)
        mask_all.append(mask_pre)

        np.savetxt('{}/c_m_pre.txt'.format(out_path), np.array(response_all))
        np.savetxt('{}/b_m_pre.txt'.format(out_path), np.array(mask_all))
        sitk.WriteImage(sitk.GetImageFromArray(img_all), '{}/Riner.nii'.format(out_path))