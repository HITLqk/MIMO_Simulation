import numpy as np
import os
import json
import matplotlib.pyplot as plt


def process_step6_virtual_array():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    input_dir = './radar_sim_data/step4_velocity'
    output_dir = './radar_sim_data/step6_virtual_array'
    config_path = './radar_sim_data/tx_signals/radar_config.json'
    gt_path = './radar_sim_data/rx_signals/ground_truth.json'

    os.makedirs(output_dir, exist_ok=True)

    # 加载系统参数
    with open(config_path, 'r') as f:
        config = json.load(f)

    # 加载 Ground Truth 用于验证
    gt_phi = 0
    if os.path.exists(gt_path):
        with open(gt_path, 'r') as f:
            gt_phi = json.load(f)['Phi']

    # 加载 Step 4 输出的复数矩阵
    # Shape: [Tx=4, Rx=4]
    # 这是在最佳波位、最佳距离门、最佳速度处的复数峰值数据
    input_file = os.path.join(input_dir, 'music_input_data.npy')

    if not os.path.exists(input_file):
        print("错误：找不到输入数据 music_input_data.npy")
        return

    mimo_matrix = np.load(input_file)
    print(f"--- 开始步骤6: 虚拟孔径合成 ---")
    print(f"输入数据维度: {mimo_matrix.shape} (Tx, Rx)")

    # ==========================================
    # 2. 合成虚拟阵列 (Virtual Array Construction)
    # ==========================================
    # 虚拟阵元数 = (Nt-1) + (Nr-1) + 1 = 3 + 3 + 1 = 7
    num_virtual = 7
    virtual_array = np.zeros(num_virtual, dtype=np.complex64)
    redundancy_count = np.zeros(num_virtual, dtype=int)

    print("\n[合成过程]")
    # 遍历所有 Tx 和 Rx 组合
    for tx in range(4):
        for rx in range(4):
            # 虚拟索引 u
            u = tx + rx

            # 提取信号
            signal_val = mimo_matrix[tx, rx]

            # 累加 (相干叠加)
            virtual_array[u] += signal_val
            redundancy_count[u] += 1

            # 打印中间组合 (调试用)
            if u == 3:  # 观察中间最密集的阵元
                print(f"  Virtual Element 3 <- Tx{tx} + Rx{rx} (Val: {signal_val:.2e})")

    print("\n[合成结果]")
    for u in range(num_virtual):
        print(f"  Virtual Element {u}: 叠加了 {redundancy_count[u]} 对组合")

    # ==========================================
    # 3. 相位一致性检查 (Phase Linearity Check)
    # ==========================================
    # 提取相位
    phases = np.angle(virtual_array)
    phases_unwrapped = np.unwrap(phases)

    # 理论计算
    # Phase = 2*pi * d/lambda * u * sin(phi)
    # 注意：这里是虚拟阵列，阵元间距仍视为 d (因为 u=tx+rx 步进为1对应物理距离d)
    # 但需注意发射和接收带来的双倍相位效应在 u 定义中已经隐含了
    d_lambda = 0.5
    phi_rad = np.deg2rad(gt_phi)

    # 拟合斜率
    indices = np.arange(num_virtual)
    slope = np.polyfit(indices, phases_unwrapped, 1)[0]
    theory_slope = 2 * np.pi * d_lambda * np.sin(phi_rad)

    print(f"\n[相位验证]")
    print(f"  测量相位斜率: {slope:.4f} rad/idx")
    print(f"  理论相位斜率: {theory_slope:.4f} rad/idx (Phi={gt_phi}°)")

    if abs(slope - theory_slope) < 0.1:
        print("  >> 状态: 正常 (相位线性度良好)")
    else:
        print("  >> 状态: 警告 (相位偏差较大)")

    # ==========================================
    # 4. 保存与绘图
    # ==========================================
    # 保存合成后的 7x1 向量，供 MUSIC 使用
    np.save(os.path.join(output_dir, 'virtual_array_signal.npy'), virtual_array)

    # 绘图
    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.plot(indices, np.abs(virtual_array), 'o-')
    plt.title("Virtual Array Amplitude")
    plt.xlabel("Virtual Element Index (u)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    # 幅度应该是中间高两边低 (因为中间叠加次数多)

    plt.subplot(1, 2, 2)
    plt.plot(indices, phases_unwrapped, 's-', label='Measured')
    plt.plot(indices, indices * theory_slope + phases_unwrapped[0], 'r--', label='Theoretical')
    plt.title(f"Virtual Array Phase (Phi={gt_phi}°)")
    plt.xlabel("Virtual Element Index (u)")
    plt.ylabel("Unwrapped Phase (rad)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'virtual_array_check.png'))
    print(f"\n结果已保存至 {output_dir}")


if __name__ == "__main__":
    process_step6_virtual_array()