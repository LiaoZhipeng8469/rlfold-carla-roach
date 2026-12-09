img_h = 416 # 416  576
img_w = 736 #+ 416 # 736  1024  (1152=734+416)
crop_center4detect = False # True False
crop_size = (400,400)
crop_w = 416

ori_img_h = None
ori_img_w = None
multiscale_range = 5

box_thresh = 0.5

CLASSES = ("red_light",
               "yellow_light",
               "green_light",
               "person",
               "vehicle")

# CLASSES = ("R",
#            "Y",
#            "G",
#            "Psn",
#            "Car")

num_classes = len(CLASSES)

batch_size = 32 #32

net = dict(
    type='MultiHeadsDetector',
)

SNN = dict(
    type='STBP',  # QCFS  STBP  NONE
    multi_step_snn=False,
    time_step=4,
)

v_threshold=0.5
surrogate_function=['PseudoSpike','Atan'][0]

backbone = dict(
    type='SpikingDarknetWrapper',
    darknet='spiking_darknet7',
    init_weight=True,
    extract_features=True,
    out_conv=False,
    neuro={'type':'IFNode','v_threshold':v_threshold,
           'surrogate_function':surrogate_function},
)

featuremap_out_channel = [64, 128, 256, 1024]

# data for box detect
max_boxes = 256
anchors_mask=[[3, 4, 5], [0, 1, 2]]

bbox_heads = dict(type='SpikingYoloV3Tiny_Head',
                num_classes=num_classes,
                init_weight=True,
                anchors_mask=anchors_mask,
                in_chns=featuremap_out_channel,
                neuros=[{'type':'IFNode','v_threshold':v_threshold,'surrogate_function':surrogate_function},
                        {'type':'NonSpikeIFNode','surrogate_function':surrogate_function}])

yolo_loss=dict(num_classes=num_classes,
               anchors=[[ 10., 14.],[ 23., 27.],[ 37., 58.],[ 81., 82.],[135., 169.],[344., 319.]],
               input_shape=(int(img_h),int(img_w)),
               anchors_mask=anchors_mask,
               )

no_aug_epochs = 20
epochs = 300 
num_iters_per_epoch = 16551 // batch_size
total_iter = num_iters_per_epoch * epochs

# training param
optimizer={'SGD'    :dict(type='SGD', lr = 0.01/64 * batch_size, momentum=0.9,nesterov=True),
           'RMSprop':dict(type='RMSprop', lr=0.00002, weight_decay=1e-8, momentum=0.9),
           'AdamW'  :dict(type='AdamW', lr=1e-3, betas=(0.9, 0.999), eps=1e-8),
           'Adam'   :dict(type='AdamW', lr=1e-3, betas = (0.937, 0.999)),
}['SGD']
paramgroup=['weight_bias_bn'][0]

scheduler = {'PolyLR'     : dict(type = 'PolyLR', max_iters=total_iter, power=0.9),
             'StepLR'     : dict(type = 'StepLR', step_size=1, gamma=0.95),
             'MultiStepLR': dict(type = 'MultiStepLR', milestones=[30, 70, 100], gamma=0.2),
             'CAWR'       : dict(type = 'CosineAnnealingWarmRestarts', T_0=10, T_mult=2, eta_min=1),
             'CAL'        : dict(type = 'CosineAnnealingLR', T_max=5, eta_min=0, last_epoch=-1, verbose=False),
             'YWC'        : dict(type = 'YOLOXWarmCosLR',  
                                 warmup_epochs=5,
                                 num_iters_per_epoch=num_iters_per_epoch,
                                 tot_num_epochs=epochs,
                                 min_lr_ratio=0.05,
                                 warmup_lr_start=0,
                                 steps_at_iteration=[50000],
                                 reduction_at_step=0.5,),
             }['YWC']

# print(scheduler['type'])
warmup= [None,
         dict(type = 'SquareWarmup', warmup_period=1000, scale=0.1),][0]

seg_loss_weight = 1.0
eval_ep = 5
save_ep = 50


keep_size =True # for VOC dataset as the images shape are different from each other
bbox_order = 'xywhc'
bbox_norm = True
img_mean=[0]
img_std=[1.0]
train_process = [
    dict(type='GenerateBox',
        transforms = (          
            dict(
                name = 'Affine',
                parameters = dict(
                    translate_px = dict(
                        x = (-25, 25),
                        y = (-10, 10)
                    ),
                    rotate=(-6, 6),
                    scale=(0.85, 1.15),
                    cval=128,
                )
            ),
            dict(
                name = 'HorizontalFlip',
                parameters = dict(
                    p=0.5
                ),
            ),
            dict(
                name = 'ContrastNormalization', # 对比度增强
                parameters = dict(
                    alpha=(0.5, 1.5),
                    per_channel=0.5
                ),
            ),
            dict(
                name = 'AddToHueAndSaturation', # 色调和饱和度的调整
                parameters = dict(
                    value=(-30, 30),
                    per_channel=True
                ),
            ),
        ),
        wh = (img_w, img_h),
        nb_classes=num_classes,
        keep_size=keep_size,
        bbox_order=bbox_order, # ltrbc
        norm_box=bbox_norm,
        mean=img_mean,
        std=img_std,
    ),
    dict(type='ToTensor', keys=['img','bounding_box']),
]


val_process = [
    dict(type='GenerateBox',
        wh = (img_w, img_h),
        nb_classes=num_classes,
        keep_size=keep_size,
        bbox_order=bbox_order, # ltrbc
        mean=img_mean,
        std=img_std
    ),
    dict(type='ToTensor', keys=['img']),
]


dataset_path = './data/VOC2007'
dataset_type = 'PascalDetection'

mosaic = dict(mosaic_prob=1.0,
              enable_mixup=True,
              mixup_prob=0.9,
              mixup_scale=(0.5, 1.5))

dataset = dict(
    train=dict(
        type=dataset_type,
        data_root=dataset_path,
        split='train',
        mosaic=mosaic,
        processes=train_process,
    ),
    val=dict(
        type=dataset_type,
        data_root=dataset_path,
        split='val',
        coco_eval=True,
        processes=val_process,
    ),
    test=dict(
        type=dataset_type,
        data_root=dataset_path,
        split='val',
        coco_eval=True,
        processes=val_process,
    )
)

workers = 16 
log_interval = 50
lr_update_by_epoch=False # True
