# from modules.quantize import quantize, quantize_grad, QConv2d, QLinear, RangeBN
# 上述导入语句被注释掉，意味着当前未使用 `modules.quantize` 模块中的功能。

import os  # 导入操作系统接口模块，用于文件和目录操作
import torch.nn as nn  # 导入 PyTorch 的神经网络模块，并简化命名为 `nn`
import shutil  # 导入高级文件操作模块，如复制和删除文件
from modules.quantization_cpu_np_infer import QConv2d, QLinear  # 从自定义模块导入量化卷积层和量化线性层
import numpy as np  # 导入 NumPy 库，用于数值计算和数组操作
import torch  # 导入 PyTorch 主模块
from utee import wage_quantizer  # 从自定义模块 `utee` 导入量化工具 `wage_quantizer`
from modules.floatrange_cpu_np_infer import FConv2d, FLinear

# 定义前向钩子函数，用于在层的前向传播时记录输入和权重
def Neural_Sim(self, input, output):
    # 生成当前层输入、权重和旧权重的文件名
    input_file_name = './layer_record/input' + str(self.name) + '.csv'
    weight_file_name = './layer_record/weight' + str(self.name) + '.csv'
    weightOld_file_name = './layer_record/weightOld' + str(self.name) + '.csv'

    # 打开或创建用于记录追踪命令的脚本文件，追加模式
    f = open('./layer_record/trace_command.sh', "a")

    # 打开或创建用于记录输入激活活动度的CSV文件，追加模式
    input_activity = open('./input_activity.csv', "a")

    # 使用 `wage_quantizer` 对当前层的权重进行量化
    weight_q = wage_quantizer.Q(self.weight, self.wl_weight)

    # 将量化后的权重写入到指定的CSV文件中
    write_matrix_weight(weight_q.cpu().data.numpy(), weight_file_name)

    # 判断当前层是否为卷积层（权重维度大于2）
    if len(self.weight.shape) > 2:
        k = self.weight.shape[-1]  # 获取卷积核的大小（假设为正方形）
        padding = self.padding  # 获取卷积层的填充大小
        stride = self.stride  # 获取卷积层的步幅

        # 处理卷积层的激活，转换为适合硬件模拟的格式，并计算活动度
        activity = write_matrix_activation_conv(
            stretch_input(input[0].cpu().data.numpy(), k, padding, stride),  # 对输入激活进行滑动窗口处理
            None,  # 未使用的参数，占位符
            self.wl_input,  # 输入激活的量化位宽
            input_file_name  # 输入激活保存的CSV文件名
        )

        # 将活动度写入 `input_activity.csv`，以逗号分隔
        input_activity.write(str(activity) + ",")
    else:
        # 处理全连接层的激活，转换为适合硬件模拟的格式，并计算活动度
        activity = write_matrix_activation_fc(
            input[0].cpu().data.numpy(),  # 获取输入激活的NumPy数组
            None,  # 未使用的参数，占位符
            self.wl_input,  # 输入激活的量化位宽
            input_file_name  # 输入激活保存的CSV文件名
        )

        # 根据层名称决定是否换行，通常最后一层需要换行
        if (str(self.name) == 'FC2_'):
            input_activity.write(str(activity) + "\n")
        else:
            input_activity.write(str(activity) + ",")

    # 将当前层的权重文件、新旧权重文件、输入激活文件和活动度写入追踪命令脚本
    f.write(weight_file_name + ' ' + weightOld_file_name + ' ' + input_file_name + ' ' + str(activity) + ' ')


# 定义函数，将权重矩阵写入CSV文件
def write_matrix_weight(input_matrix, filename):
    cout = input_matrix.shape[0]  # 获取输出通道数（假设为权重矩阵的第一个维度）
    weight_matrix = input_matrix.reshape(cout, -1).transpose()  # 重塑并转置权重矩阵，使每行代表一个权重值
    np.savetxt(filename, weight_matrix, delimiter=",", fmt='%10.5f')  # 将权重矩阵保存为CSV文件，格式化为浮点数


# 定义函数，处理卷积层的激活数据，并写入CSV文件
def write_matrix_activation_conv(input_matrix, fill_dimension, length, filename):
    # 初始化一个字符串类型的矩阵，用于存储二进制激活数据
    filled_matrix_b = np.zeros([input_matrix.shape[2], input_matrix.shape[1] * length], dtype=str)

    # 将输入激活转换为二进制表示，并获取缩放因子
    filled_matrix_bin, scale = dec2bin(input_matrix[0, :], length)

    # 填充二进制激活数据到矩阵中，每隔 `length` 位进行填充
    for i, b in enumerate(filled_matrix_bin):
        filled_matrix_b[:, i::length] = b.transpose()

    # 计算活动度（所有激活位的总和除以矩阵中元素的总数）
    activity = np.sum(filled_matrix_b.astype(float), axis=None) / np.size(filled_matrix_b)

    # 将二进制激活数据保存为CSV文件，格式化为字符串
    np.savetxt(filename, filled_matrix_b, delimiter=",", fmt='%s')

    # 返回计算得到的活动度
    return activity


# 定义函数，处理全连接层的激活数据，并写入CSV文件
def write_matrix_activation_fc(input_matrix, fill_dimension, length, filename):
    # 初始化一个字符串类型的矩阵，用于存储二进制激活数据
    filled_matrix_b = np.zeros([input_matrix.shape[1], length], dtype=str)

    # 将输入激活转换为二进制表示，并获取缩放因子
    filled_matrix_bin, scale = dec2bin(input_matrix[0, :], length)

    # 填充二进制激活数据到矩阵中
    for i, b in enumerate(filled_matrix_bin):
        filled_matrix_b[:, i] = b

    # 计算活动度（所有激活位的总和除以矩阵中元素的总数）
    activity = np.sum(filled_matrix_b.astype(float), axis=None) / np.size(filled_matrix_b)

    # 将二进制激活数据保存为CSV文件，格式化为字符串
    np.savetxt(filename, filled_matrix_b, delimiter=",", fmt='%s')

    # 返回计算得到的活动度
    return activity


# 定义函数，对输入激活进行滑动窗口处理，并拉伸为适合硬件模拟的格式
def stretch_input(input_matrix, window_size=5, padding=(0, 0), stride=(1, 1)):
    input_shape = input_matrix.shape
    item_num = ((input_shape[2] + 2 * padding[0] - window_size) / stride[0] + 1) * \
               ((input_shape[3] + 2 * padding[1] - window_size) / stride[1] + 1)

    output_matrix = np.zeros((input_shape[0], int(item_num), input_shape[1] * window_size * window_size))

    iter = 0
    # 使用stride进行跳跃
    for i in range(0, input_shape[2] - window_size + 1, stride[0]):
        for j in range(0, input_shape[3] - window_size + 1, stride[1]):
            for b in range(input_shape[0]):
                output_matrix[b, iter, :] = input_matrix[b, :, i:i + window_size, j:j + window_size].reshape(
                    input_shape[1] * window_size * window_size)
            iter += 1

    return output_matrix



# 定义函数，将十进制数转换为二进制表示，并返回缩放因子
def dec2bin(x, n):
    y = x.copy()  # 复制输入数组，避免修改原始数据
    out = []  # 初始化二进制表示列表
    scale_list = []  # 初始化缩放因子列表
    delta = 1.0 / (2 ** (n - 1))  # 计算缩放因子
    x_int = x / delta  # 将输入数值按缩放因子转换为整数表示

    base = 2 ** (n - 1)  # 初始化基数，从最高位开始

    # 处理符号位：正数为0，负数为1
    y[x_int >= 0] = 0
    y[x_int < 0] = 1
    rest = x_int + base * y  # 计算剩余部分
    out.append(y.copy())  # 添加符号位的二进制表示到输出列表
    scale_list.append(-base * delta)  # 添加符号位的缩放因子（负数）

    # 处理剩余的位
    for i in range(n - 1):
        base = base / 2  # 更新基数，逐位处理
        y[rest >= base] = 1  # 如果剩余部分大于等于当前基数，设置当前位为1
        y[rest < base] = 0  # 否则，设置当前位为0
        rest = rest - base * y  # 更新剩余部分
        out.append(y.copy())  # 添加当前位的二进制表示到输出列表
        scale_list.append(base * delta)  # 添加当前位的缩放因子到缩放因子列表

    # 返回二进制表示和缩放因子
    return out, scale_list


# 定义函数，将二进制表示转换回十进制数
def bin2dec(x, n):
    bit = x.pop(0)  # 提取符号位
    base = 2 ** (n - 1)  # 初始化基数，从最高位开始
    delta = 1.0 / (2 ** (n - 1))  # 计算缩放因子
    y = -bit * base  # 处理符号位：如果符号位为1，y为负基数，否则为0
    base = base / 2  # 更新基数，逐位处理

    # 处理剩余的位
    for bit in x:
        y = y + base * bit  # 累加当前位的贡献
        base = base / 2  # 更新基数

    out = y * delta  # 应用缩放因子，得到最终的十进制数值
    return out  # 返回十进制数值


# 定义函数，移除所有注册的钩子
def remove_hook_list(hook_handle_list):
    for handle in hook_handle_list:
        handle.remove()  # 移除当前钩子


# 定义函数，设置硬件模拟评估，注册前向钩子并生成追踪命令
def hardware_evaluation(model, wl_weight, wl_activation, subArray, parallelRead, model_name, mode):
    global model_n, FP
    model_n = model_name
    FP = 1 if mode == 'FP' else 0

    hook_handle_list = []
    if not os.path.exists('./layer_record_' + str(model_name)):
        os.makedirs('./layer_record_' + str(model_name))
    if os.path.exists('./layer_record_' + str(model_name) + '/trace_command.sh'):
        os.remove('./layer_record_' + str(model_name) + '/trace_command.sh')
    f = open('./layer_record_' + str(model_name) + '/trace_command.sh', "w")
    f.write('./NeuroSIM/main ./NeuroSIM/NetWork_' + str(model_name) + '.csv ' + str(wl_weight) + ' ' + str(
        wl_activation) + ' ' + str(subArray) + ' ' + str(parallelRead) + ' ')

    for i, layer in enumerate(model.modules()):
        if isinstance(layer, (FConv2d, QConv2d, nn.Conv2d)) or isinstance(layer, (FLinear, QLinear, nn.Linear)):
            hook_handle_list.append(layer.register_forward_hook(Neural_Sim))
    return hook_handle_list


# 定义函数，在权重更新前保存旧权重的量化表示
def pre_save_old_weight(oldWeight, name, wl_weight):
    # 创建 `layer_record` 目录（如果不存在）
    if not os.path.exists('./layer_record'):
        os.makedirs('./layer_record')

    # 生成旧权重的文件名
    weight_file_name = './layer_record/Oldweight' + str(name) + '.csv'

    # 使用 `wage_quantizer` 对旧权重进行量化
    weight_q = wage_quantizer.Q(oldWeight, wl_weight)

    # 将量化后的旧权重写入到指定的CSV文件中
    write_matrix_weight(weight_q.cpu().data.numpy(), weight_file_name)