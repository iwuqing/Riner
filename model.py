# -*- coding: utf-8 -*-
import torch
import torch.nn as nn

class response_estimator(nn.Module):
    def __init__(self, c_m, c_m_train):
        super(response_estimator, self).__init__()
        # dim [num_det, ]
        self.c_m = nn.Parameter(torch.tensor(c_m, dtype=torch.float), requires_grad=c_m_train)

    def forward(self, det_id):
        return nn.functional.relu(self.c_m[det_id])
