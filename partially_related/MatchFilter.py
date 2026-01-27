import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.fft


class PulseCompressor:
    def __init__(self):
        # 输出目录
        self.output_dir = 'output/pulse_compressed'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        # 物理参数 (需与之前一致)
        self.c = 3e8
        self.Fs = 600e6

    def load_data(self):
        """加载发射和接收数据"""
        # 1. 加载发射数据 (包含正交基底S和LFM参考)
        tx_path = 'output/transmit_data_chirp_0.npy'
        if not os.path.exists(tx_path):
            raise FileNotFoundError(f"找不到发射数据: {tx_path}")
        self.tx_data = np.load(tx_path, allow_pickle=True).item()

        # 2. 加载接收数据立方体 (Nr x L x P)
        rx_path = 'output/received_data_cube.npy'
        if not os.path.exists(rx_path):
            raise FileNotFoundError(f"找不到接收数据: {rx_path}")
        self.rx_cube = np.load(rx_path)

        # 获取维度信息
        self.S = self.tx_data['S']  # (M, L)
        self.LFM = self.tx_data['LFM_ref']  # (L,)

        self.M, self.L = self.S.shape  # 发射通道数, 快时间点数
        self.Nr, _, self.P = self.rx_cube.shape  # 接收阵元数, _, 脉冲数

        print(f"数据加载完成:")
        print(f"  - 接收阵元 (Nr): {self.Nr}")
        print(f"  - 虚拟发射通道 (M): {self.M}")
        print(f"  - 快时间点数 (L): {self.L}")
        print(f"  - 慢时间脉冲数 (P): {self.P}")

    def prepare_reference(self):
        """
        准备匹配滤波参考信号
        S_ref = S * LFM (时域点乘)
        计算 FFT(S_ref) 的共轭，用于频域相关
        """
        print("正在构建参考信号与频域响应...")

        # 广播 LFM 信号到所有 M 个通道
        # S_ref 维度: (M, L)
        self.S_ref = self.S * self.LFM[np.newaxis, :]

        # 预计算参考信号的 FFT 并取共轭
        # 匹配滤波: Z(f) = Y(f) * conj(S(f))
        self.S_ref_fft_conj = np.conj(scipy.fft.fft(self.S_ref, axis=1))

    def process_and_save(self):
        """
        逐脉冲进行脉冲压缩和通道分离，并保存到本地
        输出维度: (Nr, M, L) per pulse
        """
        print(f"开始脉冲压缩处理 (共 {self.P} 个脉冲)...")
        print(f"注意: 生成的总数据量较大，将分文件保存至 {self.output_dir}")

        for p in range(self.P):
            # 1. 提取当前脉冲的接收数据: (Nr, L)
            rx_pulse = self.rx_cube[:, :, p]

            # 2. 接收信号 FFT: (Nr, L)
            rx_fft = scipy.fft.fft(rx_pulse, axis=1)

            # 3. 频域匹配滤波 (Broadcasting)
            # 目标维度: (Nr, M, L)
            # rx_fft:        (Nr, 1, L)
            # S_ref_fft_conj:(1,  M, L)
            rx_fft_exp = rx_fft[:, np.newaxis, :]
            ref_fft_exp = self.S_ref_fft_conj[np.newaxis, :, :]

            # 核心运算: 通道分离与压缩
            compressed_fft = rx_fft_exp * ref_fft_exp

            # 4. IFFT 变换回时域
            compressed_time = scipy.fft.ifft(compressed_fft, axis=2)

            # 5. 保存数据 (转换为 complex64 节省空间)
            # 维度: (64, 64, 24000) ~ 750MB
            result = compressed_time.astype(np.complex64)

            save_path = os.path.join(self.output_dir, f'pulse_{p:03d}.npy')
            np.save(save_path, result)

            if (p + 1) % 5 == 0:
                print(f"  已处理脉冲: {p + 1}/{self.P}")

        print("所有脉冲处理完毕。")

    def visualize_result(self, pulse_idx=0):
        """
        验证: 读取一个处理后的脉冲，进行非相干积累，检查距离像
        """
        file_path = os.path.join(self.output_dir, f'pulse_{pulse_idx:03d}.npy')
        if not os.path.exists(file_path):
            print(f"无法找到文件用于验证: {file_path}")
            return

        print(f"正在验证脉冲 {pulse_idx} 的距离像...")
        # 加载数据: (Nr, M, L)
        data = np.load(file_path)

        # 非相干积累: 对所有收发通道 (Nr*M) 的能量求和
        # Sum(|Z|^2)
        power_profile = np.sum(np.abs(data) ** 2, axis=(0, 1))

        # 转 dB
        power_db = 10 * np.log10(power_profile + 1e-15)
        power_db = power_db - np.max(power_db)  # 归一化

        # 距离轴
        range_axis = np.arange(len(power_profile)) * self.c / (2 * self.Fs)

        # 绘图
        plt.figure(figsize=(10, 6))
        plt.plot(range_axis, power_db)

        # 标记真值 (根据之前设定的场景)
        targets = [500, 700, 1000]
        for t in targets:
            plt.axvline(x=t, color='r', linestyle='--', alpha=0.6, label=f'True {t}m')

        plt.title(f'Pulse Compression Result (Pulse {pulse_idx}) - Non-coherent Integration')
        plt.xlabel('Range (m)')
        plt.ylabel('Normalized Amplitude (dB)')
        plt.xlim(0, 1500)
        plt.ylim(-60, 5)
        plt.legend()
        plt.grid(True)

        check_path = 'output/pulse_compression_check.png'
        plt.savefig(check_path)
        print(f"验证图片已保存至: {check_path}")


if __name__ == "__main__":
    pc = PulseCompressor()
    try:
        pc.load_data()
        pc.prepare_reference()
        pc.process_and_save()
        pc.visualize_result(0)
    except Exception as e:
        print(f"发生错误: {e}")