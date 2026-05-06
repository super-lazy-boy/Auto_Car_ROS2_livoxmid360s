import sys
if sys.prefix == '/usr':
    sys.real_prefix = sys.prefix
    sys.prefix = sys.exec_prefix = '/home/zaq/code/Auto_Car/ws_livox/install/fw_mid_ctrl'
