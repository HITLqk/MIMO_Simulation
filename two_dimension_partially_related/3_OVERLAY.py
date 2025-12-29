import numpy as np
import os
import json
import time


def process_step1_dbf():
    # ==========================================
    # 1. 路径与配置
    # ==========================================
    rx_dir = './radar_sim_data/rx_signals'
    output_dir = './radar_sim_data/step1_dbf'
    config_path = './radar_sim_data/tx_signals/radar_config.json'

    if not os.path.exists(config_path):
        print("错误：找不到配置文件。")
        return

    os.makedirs(output_dir, exist_ok=True)

    with open(config_path, 'r') as f:
        config = json.load(f)

    # 提取参数
    num_bursts = config['num_bursts']
    fov_deg = config['fov_deg']
    d_lambda = 0.5  # d/lambda = 0.5

    # 重建扫描角度列表 (必须与发射端完全一致)
    scan_angles = np.linspace(-fov_deg / 2, fov_deg / 2, num_bursts)

    print(f"--- 开始步骤1: 接收DBF与子阵叠加 ---")
    print(f"输入目录: {rx_dir}")
    print(f"输出目录: {output_dir}")

    # ==========================================
    # 2. 循环处理每个 Burst
    # ==========================================
    for b in range(num_bursts):
        t0 = time.time()
        theta_deg = scan_angles[b]
        theta_rad = np.deg2rad(theta_deg)

        # 2.1 加载原始接收数据
        # 维度: [Nx=4, Ny=4, Frame=256, Chirp=4, Sample=3000]
        input_file = os.path.join(rx_dir, f'burst_{b:02d}_rx.npy')
        if not os.path.exists(input_file):
            print(f"跳过 Burst {b}: 文件不存在")
            continue

        raw_data = np.load(input_file)

        # 2.2 计算横向补偿权值 (Rx Beamforming Weights)
        # 发射时相位是 +，接收补偿时我们需要 "拉回" 相位，所以是 -
        # Weight(nx) = exp( -j * 2*pi * d/lambda * nx * sin(theta) )
        # 维度: [Nx=4]
        nx_indices = np.arange(4)
        weights = np.exp(-1j * 2 * np.pi * d_lambda * nx_indices * np.sin(theta_rad))

        # 2.3 执行相位补偿与叠加
        # 利用 Numpy 的广播机制
        # raw_data: [4, 4, 256, 4, 3000] (axis 0 is Nx)
        # weights:  [4]
        # weights[:, None, None, None, None] 扩展为 [4, 1, 1, 1, 1] 以匹配维度

        weighted_data = raw_data * weights[:, None, None, None, None]

        # 沿 Nx 轴 (axis 0) 求和
        # Output: [Ny=4, Frame=256, Chirp=4, Sample=3000]
        dbf_output = np.sum(weighted_data, axis=0)

        # 2.4 保存结果
        output_file = os.path.join(output_dir, f'burst_{b:02d}_dbf.npy')
        np.save(output_file, dbf_output)

        elapsed = time.time() - t0
        print(
            f"Burst {b:02d} (Theta {theta_deg:5.1f}°): 完成 DBF 叠加 -> Shape {dbf_output.shape}, 耗时 {elapsed:.2f}s")

    print("\n[Success] 所有 Burst 处理完毕。")
    print(f"数据已保存至: {output_dir}")

    # ==========================================
    # 3. 简单验证 (检查叠加增益)
    # ==========================================
    # 理论上，如果是相干叠加，幅度应该放大约4倍，功率放大16倍 (12dB)
    # 我们可以对比一下叠加前后的平均幅度
    print("\n[验证] 叠加增益检查 (Burst 0):")
    raw_amp = np.mean(np.abs(raw_data))  # 使用最后一次循环的数据
    dbf_amp = np.mean(np.abs(dbf_output))
    gain = dbf_amp / raw_amp
    print(f"  原始平均幅度: {raw_amp:.4f}")
    print(f"  叠加平均幅度: {dbf_amp:.4f}")
    print(f"  幅度增益: {gain:.2f} (理论值: 4.0)")

    if gain > 3.5:
        print("  >> 状态: 正常 (相干积累有效)")
    else:
        print("  >> 状态: 警告 (增益偏低，可能相位未对齐)")


if __name__ == "__main__":
    process_step1_dbf()