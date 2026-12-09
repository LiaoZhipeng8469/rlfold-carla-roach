import torch
import torch.nn as nn
import numpy as np
from wl_code.model.spiking_darknet import _initialize_weights
from wl_code.model.snn.spiking_wrappers import  SpikConv, NonSpikConv
from wl_code.model.yolo_loss import YOLOLoss
from wl_code.model.utils_bbox import DecodeBox

class SpikingYoloV3Tiny_Head(nn.Module):
    def __init__(self, num_classes: int = 80,
                 init_weight: bool = True,
                 anchors_mask=[[3, 4, 5], [0, 1, 2]],
                 in_chns=[256,1024],
                 neck=True,
                 neuros=[{'type':'IF'},{'type':'NonSpikeIF'}],
                 cfg=None) -> None:
        super().__init__()
        self.cfg=cfg
        if init_weight:
            self.apply(_initialize_weights)

        self.neck = nn.Sequential(
            SpikConv(in_channels=in_chns[-1], out_channels=256, kernel_size=1,neuro=neuros[0]),
        ) if neck else None
        self.head1 = nn.Sequential(
            SpikConv(in_channels=256 if neck else in_chns[-1], out_channels=512, kernel_size=3,neuro=neuros[0]),
            NonSpikConv(in_channels=512,out_channels=len(anchors_mask[0]) * (num_classes + 5),kernel_size=1,
                stride=1,bias=True,neuro=neuros[1])
        )
        self.branch = nn.Sequential(
            SpikConv(in_channels=256, out_channels=128, kernel_size=1,neuro=neuros[0]),
            nn.Upsample(scale_factor=2, mode='nearest')
        )
        self.head2 = nn.Sequential(
            SpikConv(in_channels=in_chns[-2]+128, out_channels=256, kernel_size=3,neuro=neuros[0]),
            NonSpikConv(in_channels=256, out_channels=len(anchors_mask[1]) * (num_classes + 5), kernel_size=1,
                      stride=1, bias=True, neuro=neuros[1])
        )

    def forward(self, features,**kwargs):
        assert len(features)>=2
        f1,f2 = features[-2:]

        if self.neck:
            x = self.neck(f2)
        else:
            x=f2
        out1 = self.head1(x)

        x = self.branch(x)
        x = torch.cat([f1, x], dim=1)
        out2 = self.head2(x)

        output = {'pred_boxes': [out1, out2]}
        return output
    
    def infer_snn(self, inputs, post_process=False,**kwargs):
        output = self.forward(inputs, **kwargs)
        return output

    def loss(self,output, batch):
        params = self.cfg.yolo_loss

        pred_boxes = output['pred_boxes']
        targets = batch['bounding_box']

        img_shape = batch['img'].shape[2:4]

        yolo_loss = YOLOLoss(cuda=pred_boxes[0].is_cuda, **params)
        loss_value_all = 0
        num_pos_all = 0

        for l in range(len(pred_boxes)):
            loss_item, num_pos = yolo_loss(l, pred_boxes[l], targets,img_shape=img_shape)
            loss_value_all += loss_item
            num_pos_all += num_pos
        boxes_loss = loss_value_all / num_pos_all

        return {'bbox_loss': boxes_loss, 'loss_stats': {'bbox_loss': boxes_loss}}

    def get_bboxes(self,output):
        pred_boxes = output['pred_boxes']
        params = self.cfg.yolo_loss
        bbox_util = DecodeBox(**params)
        if self.cfg.ori_img_h is None or self.cfg.ori_img_w is None:
            init_image_shape = np.array([self.cfg.img_h, self.cfg.img_w])
        else:
            init_image_shape = np.array([self.cfg.ori_img_h, self.cfg.ori_img_w])

        with torch.no_grad():
            outputs = bbox_util.decode_box(pred_boxes)
            results = bbox_util.non_max_suppression(torch.cat(outputs, 1), bbox_util.num_classes,
                                                    bbox_util.input_shape,
                                                    init_image_shape, False, 
                                                    conf_thres=0.001, nms_thres=0.5,
                                                    # conf_thres=0.5, nms_thres=0.3,
                                                    )
        batch_boxes = []
        for result in results:
            if result is None:
                batch_boxes.append([])
                continue

            top_label = np.array(result[:, 6], dtype='int32')
            top_conf = result[:, 4] * result[:, 5]
            top_boxes = result[:, :4]
            max_boxes = 100
            top_100 = np.argsort(top_conf)[::-1][:max_boxes]
            top_boxes = top_boxes[top_100]
            top_conf = top_conf[top_100]
            top_label = top_label[top_100]

            boxes = []
            for i, c in list(enumerate(top_label)):
                predicted_class = int(c)
                box = top_boxes[i]
                score = top_conf[i]

                top, left, bottom, right = box
                if c >=  bbox_util.num_classes:
                    continue
                # boxes.append({'box': [top, left, bottom, right], 'class': predicted_class, 'score': score})
                boxes.append({'box': [left, top, right, bottom], 'class': predicted_class, 'score': score})
            batch_boxes.append(boxes)

        return batch_boxes

