
from torch.nn import BatchNorm2d,BatchNorm1d,LayerNorm,InstanceNorm1d
# from .stbp.helper_layers import tdBatchNorm

norm_dict={
    'BN':BatchNorm2d,
    # 'tdBN':tdBatchNorm,
    'BN1d':BatchNorm1d,
    'LN':LayerNorm,
    'IN1d':InstanceNorm1d,
}

def get_norm(param, num_features):
    assert isinstance(param, dict) and 'type' in param
    args = param.copy()
    obj_type = args.pop('type') 
    if obj_type is None or obj_type not in norm_dict.keys():
        return None
    args['num_features']=num_features
    return norm_dict[obj_type](**args)