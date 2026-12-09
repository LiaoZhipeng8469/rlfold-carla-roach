# encoding: utf-8

import sys
sys.path.append('/home/why/ws_zhang/carla-roach')

import os
# from yolox.data import get_yolox_datadir
# from yolox.exp import Exp as BaseExp

import random
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from tqdm import tqdm

# from detection.models.registry import build_backbones, build_aggregator, build_heads, build_necks,build_head
from spikingjelly.clock_driven import functional
from wl_code.model.spiking_darknet import SpikingDarknetWrapper
from wl_code.model.spiking_yolo_head import SpikingYoloV3Tiny_Head
from wl_code.model.config import Config

from wl_code.model.resnet import ResNetWrapper
from wl_code.model.yolo_head import YoloV3_Head

# from detection.models.registry import build_backbones, build_aggregator, build_heads, build_necks,build_head
from wl_code.model.snn.qcfs.utils import replace_activation_by_floor, replace_activation_by_neuron, replace_maxpool2d_by_avgpool2d,reset_net,replace_activation_by_slip,search_fold_and_remove_bn
from wl_code.model.snn.multi_step_layers import replace_ss_by_ms

# v_threshold=0.5
# surrogate_function=['PseudoSpike','Atan'][0]
# time_step = 4

import cv2  

def resizepad(image, in_shape=(480,320),):
    repad_img = np.ones((in_shape[1],in_shape[0],3))*114
    h, w, _=image.shape
    r = min(in_shape[0]/w,in_shape[1]/h)
    image=cv2.resize(image,(int(w*r),int(h*r)))
    nh,nw,_=image.shape
    repad_img[:nh,:nw,:]=image
    return repad_img

def pre_process(image,device, in_shape=(480,320)):
    image=cv2.resize(image,in_shape)
    # image = image / 255.
    image=np.expand_dims(image.transpose((2,0,1)),axis=0)
    input = torch.from_numpy(np.array(image)).type(torch.FloatTensor)
    return input.to(device)

def draw_on_frame(frame, boxes, CLASSES, box_thresh=0.1):
    if isinstance(boxes,torch.Tensor):
        boxes = boxes.cpu().numpy()

    colors=[(0, 0, 255),(0, 255, 255),(0, 255, 0),(255, 0, 0),(255, 255, 0)]
    for info in boxes:
        x1,y1,x2,y2,score,_,cat = info
        if score>box_thresh:
            cat = int(cat)
            color = colors[cat%5]
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            text = '{} {:.2}'.format(CLASSES[cat], score)

            font = cv2.FONT_HERSHEY_SIMPLEX
            fontScale = 1
            thickness = 3
            frame = cv2.putText(frame, text, (int(x1), int(y1)), font, fontScale, color, thickness, cv2.LINE_AA)

    return frame

class SpikYOLOV3(nn.Module):
    def __init__(self, cfg_pth):
        super(SpikYOLOV3, self).__init__()
        
        self.cfg = Config.fromfile(cfg_pth)
        # print(self.cfg)
        self.backbone = SpikingDarknetWrapper(darknet='spiking_darknet7',
                                              init_weight=True,
                                              extract_features=True,
                                              out_conv=False,
                                              neuro={'type':'IFNode','v_threshold':self.cfg.v_threshold,
                                                'surrogate_function':self.cfg.surrogate_function},
                                                cfg=self.cfg)
        self.neck =  None
        self.head = SpikingYoloV3Tiny_Head(num_classes=self.cfg.num_classes,
                                           init_weight=True,
                                           anchors_mask=self.cfg.anchors_mask,
                                           in_chns=self.cfg.featuremap_out_channel,
                                           neuros=[{'type':'IFNode','v_threshold':self.cfg.v_threshold,'surrogate_function':self.cfg.surrogate_function},
                                                {'type':'NonSpikeIFNode','surrogate_function':self.cfg.surrogate_function}],
                                                cfg=self.cfg)

        self.time_step = self.cfg.SNN['time_step']

    
    def forward(self, encode_x, targets=None):
        batch={'img':encode_x,'bounding_box':self.target2yolov3(targets,encode_x) if targets is not None else None}

        functional.reset_net(self)
        for t in range(self.time_step):
            if encode_x.dim() == 5:
                x = encode_x[...,t]
            else:
                x = encode_x

            fea = self.backbone(x)

            if self.neck:
                fea = self.neck(fea)

            bbox_out = self.head(fea, batch=batch)

        if self.training:
            assert targets is not None 
            bbox_loss = self.head.loss(bbox_out, batch)
            outputs = {
                "total_loss": bbox_loss['bbox_loss'],
            }
        else:
            decode_bbox = self.head.get_bboxes(bbox_out)
            outputs=self.postprocess(decode_bbox)

        return outputs
    
    def visualize(self, x, targets, save_prefix="assign_vis_"):
        
        return

    def target2yolov3(self,targets,x):
        _,_,H,W = x.shape
        temp = torch.cat((targets[...,1:],targets[...,:1]),dim=2)
        temp[...,0:4:2]*=1.0/W
        temp[...,1:4:2]*=1.0/H
        return temp
    
    def postprocess(self,batch_pred):
        post_pred=[]
        for pred in batch_pred:
            boxes=[]
            for box in pred:
                tbox = box['box'].copy()
                tbox.append(box['score'])
                tbox.append(1.0)
                tbox.append(box['class'])
                boxes.append(tbox)

            boxes = torch.from_numpy(np.array(boxes).astype(np.float32))
            post_pred.append(boxes)
        
        return post_pred
    
    def pre_image(self, image, device):
        in_shape = (self.cfg.img_w, self.cfg.img_h)
        
        
        if self.cfg.crop_center4detect:
            oin_shape=(self.cfg.img_w-self.cfg.crop_w, self.cfg.img_h)
            oimg = resizepad(image.copy(), oin_shape)

            h,w=image.shape[:2]
            crop_w,crop_h=self.cfg.crop_size
            l = max(int(w/2-crop_w/2),0)
            t = max(int(h/2-crop_h/2),0)
            r = min(int(w/2+crop_w/2),w-1)
            b = min(int(h/2+crop_h/2),h-1)

            crop_img=image[t:b,l:r,...].copy()

            cin_shape=(self.cfg.crop_w, self.cfg.img_h)

            crop_img = resizepad(crop_img, cin_shape)

            image4detect = np.concatenate((oimg,crop_img),axis=1)
        
        else:
            image4detect = resizepad(image.copy(), in_shape)

        
        input = pre_process(image4detect,device,in_shape=in_shape)
        return image4detect, input
    
    def post_result(self, image, boxes):
        CLASSES = self.cfg.CLASSES
        box_thresh = self.cfg.box_thresh

        if isinstance(boxes,torch.Tensor):
            boxes = boxes.cpu().numpy()

        colors=[(0, 0, 255),(0, 255, 255),(0, 255, 0),(255, 0, 0),(255, 255, 0)]
        detections=[]
        for info in boxes:
            x1,y1,x2,y2,score,_,cat = info
            if score>box_thresh:
                cat = int(cat)
                color = colors[cat%5]
                cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                
                label = CLASSES[cat]

                text = '{} {:.2}'.format(CLASSES[cat], score)

                font = cv2.FONT_HERSHEY_SIMPLEX
                fontScale = 0.5
                thickness = 1
                image = cv2.putText(image, text, (int(x1), int(y1)), font, fontScale, color, thickness, cv2.LINE_AA)

                obj={'box':[x1,y1,x2,y2],'label':label}
                detections.append(obj)
        return image, detections


class YOLOV3_qcfs(SpikYOLOV3):
    def __init__(self, cfg_pth):
        # super(YOLOV3_qcfs).__init__(None)
        super(SpikYOLOV3, self).__init__()
        
        self.cfg = Config.fromfile(cfg_pth)
        self.backbone = ResNetWrapper(resnet='resnet34',
                                      pretrained=False,
                                      replace_stride_with_dilation=[False, False, False],
                                      out_conv=False,
                                      cfg=self.cfg)
        
        self.neck =  None
        self.head = YoloV3_Head(num_classes=self.cfg.num_classes,
                                init_weight=True,
                                anchors_mask=self.cfg.anchors_mask,
                                in_chns=self.cfg.featuremap_out_channel,
                                cfg=self.cfg)

        self.eval_snn = False
        self.eval_time_step = 15
        self.multi_step = False

        params = self.cfg.SNN
        self.time_step = params['time_step']
        if params['type']=='QCFS':
            replace_maxpool2d_by_avgpool2d(self)
            replace_activation_by_floor(self, t=self.time_step)
            print(f'********** training time-step:{self.time_step} **********')
    
    def forward(self, x, targets=None):
        # fpn output content features of [dark3, dark4, dark5]
        if self.eval_snn:
            return self.forward_snn(x)
        fea = self.backbone(x)

        if self.neck:
            fea = self.neck(fea)

        if self.training:
            assert targets is not None
            batch={'img':x,'bounding_box':self.target2yolov3(targets,x)}
            bbox_out = self.head(fea, batch=batch)
            bbox_loss = self.head.loss(bbox_out, batch)
            outputs = {
                "total_loss": bbox_loss['bbox_loss'],
            }
        else:
            outputs = self.head(fea)
            decode_bbox = self.head.get_bboxes(outputs, sep_score=True)
            outputs=self.postprocess(decode_bbox)

        return outputs
    
    def convert2snn(self,t:int=15):
        replace_activation_by_neuron(self)
        # print('net: ',self)
        self.eval_snn = True
        self.eval_time_step = t
    
    def convert2ms(self,t:int=15,neuron='IF',delay=None):
        if not  self.eval_snn:
            self.convert2snn(t)
        else:
            self.eval_time_step = t
        
        replace_ss_by_ms(self,neuron=neuron,delay=delay)
        self.multi_step = True
        self.neuron_type=neuron

    def forward_snn(self, encode_x):
        if self.multi_step:
            return self.forward_snn_ms(encode_x)
        return self.forward_snn_ss(encode_x)

    def forward_snn_ss(self, encode_x):
        reset_net(self)

        outputs = None
        for t in range(self.eval_time_step):
            if encode_x.dim() == 5:
                x = encode_x[t]
            else:
                x = encode_x 
        
            fea = self.backbone(x)

            if self.neck:
                fea = self.neck(fea)

            mem = self.head(fea)

            if t==0:
                outputs = mem
            else:
                outputs['pred_boxes'][0]+=mem['pred_boxes'][0]
                outputs['pred_boxes'][1]+=mem['pred_boxes'][1]

        outputs['pred_boxes'][0]=outputs['pred_boxes'][0]/self.eval_time_step
        outputs['pred_boxes'][1]=outputs['pred_boxes'][1]/self.eval_time_step


        decode_bbox = self.head.get_bboxes(outputs, sep_score=True)
        outputs=self.postprocess(decode_bbox)

        return outputs
    
    def forward_snn_ms(self, encode_x):
        reset_net(self)

        encode_x.unsqueeze_(-1)
        x = encode_x.repeat(1,1,1,1, self.eval_time_step)

        fea = self.backbone(x)

        if self.neck:
            fea = self.neck(fea)

        outputs = self.head(fea)
        if self.neuron_type=='tdIF':
            rs = [2**(self.eval_time_step-1-t) for t in range(self.eval_time_step)]
            fs = 2**self.eval_time_step-1
            o1=0
            o2=0
            o3=0
            for t in range(self.eval_time_step):
                o1 += outputs['pred_boxes'][0][...,t]*rs[t]
                o2 += outputs['pred_boxes'][1][...,t]*rs[t]
                o3 += outputs['pred_boxes'][2][...,t]*rs[t]
            outputs['pred_boxes'][0] = o1/fs
            outputs['pred_boxes'][1] = o2/fs
            outputs['pred_boxes'][2] = o3/fs
        else:
            outputs['pred_boxes'][0] = torch.mean(outputs['pred_boxes'][0], dim=-1, keepdim=False)
            outputs['pred_boxes'][1] = torch.mean(outputs['pred_boxes'][1], dim=-1, keepdim=False)
            outputs['pred_boxes'][2] = torch.mean(outputs['pred_boxes'][2], dim=-1, keepdim=False)

        decode_bbox = self.head.get_bboxes(outputs, sep_score=True)
        outputs=self.postprocess(decode_bbox)

        return outputs
    


if __name__ == '__main__':
    # if torch.cuda.is_available()
    Use_tiny=False

    if Use_tiny:
        model = SpikYOLOV3('/home/why/ws_zhang/carla-roach/wl_code/model/yolo_cfg.py')
        # print(net)
        # model.cuda()
        weight_path='/home/why/ws_zhang/carla-roach/wl_code/weights/spikyolo5.pth'
    else:
        model = YOLOV3_qcfs('/home/why/ws_zhang/carla-roach/wl_code/model/yolo_cfg_qcfs.py')
        weight_path='/home/why/ws_zhang/carla-roach/wl_code/weights/yolo_qcfs0.pth'

    if torch.cuda.is_available():
        model.cuda()
        ckpt_info = torch.load(weight_path)
    else:
        ckpt_info = torch.load(weight_path,map_location='cpu')
     
    pretrained_net = ckpt_info['model']
    net_state = model.state_dict()
    state = {}
    for k, v in pretrained_net.items():
        if k not in net_state.keys() or v.size() != net_state[k].size():
            print('---> skip weights: ' + k)
            continue
        state[k] = v
    model.load_state_dict(state, strict=False)

    model.eval()

    print('-------------------- load detector yolo done! --------------------')

    in_shape = (model.cfg.img_w,model.cfg.img_h)
    device = torch.device('cpu') if not torch.cuda.is_available()  else torch.device('cuda')

    img_paths =['/home/why/ws_zhang/carla-roach/wl_code/samples/1747643724490502155.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747643730356712381.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747643970511147310.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747644212686659285.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747644213949018740.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747644215050614996.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747644557242768850.png',
                '/home/why/ws_zhang/carla-roach/wl_code/samples/1747645460387237189.png',
                # '/home/why/ws_zhang/carla-roach/wl_code/samples/berlin_000027_000019_leftImg8bit.png',
                # '/home/why/ws_zhang/carla-roach/wl_code/samples/berlin_000419_000019_leftImg8bit.png',
                # '/home/why/ws_zhang/carla-roach/wl_code/samples/001512.jpg',
                # '/home/why/ws_zhang/carla-roach/wl_code/samples/001621.jpg',
                # '/home/why/ws_zhang/carla-roach/wl_code/samples/001697.jpg',
                ]
    
    # for id,img_path in enumerate(img_paths):
    #     frame = cv2.imread(img_path)

    #     frame = resizepad(frame,in_shape)

    #     input=pre_process(frame,device,in_shape=in_shape)

    #     with torch.no_grad():
    #         output = model(input)
    #         # output = net({'img':input},forward_snn=True)
    #         # prediction = model.module.decode(output)
    #         print(output)
        
    #     frame= draw_on_frame(frame, output[0], model.cfg.CLASSES, box_thresh=0.3)

    #     cv2.imwrite('/home/why/ws_zhang/carla-roach/wl_code/outputs/draw_%d.jpg' % id,frame)

    pbar = tqdm(total=len(img_paths))    
    for id,img_path in enumerate(img_paths):
        pbar.update(1)
        pbar.set_description("Infer %d" % id)

        frame = cv2.imread(img_path)

        frame,input = model.pre_image(frame,device)

        with torch.no_grad():
            output = model(input)
        
        frame, objs =  model.post_result( frame, output[0])

        cv2.imwrite('/home/why/ws_zhang/carla-roach/wl_code/outputs/draw_%d.jpg' % id,frame)