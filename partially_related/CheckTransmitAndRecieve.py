import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal
import os


# ===============================
# 1. 配置与加载数据
# ===============================
class RadarVerifier:
    def __init__(self):
        # 物理常数 (需与生成代码一致)
        self.c = 3e8
        self.Fs = 600e6
        self.Tp = 40e-6
        self.fc = 35e9
        self.lambda_ = self.c / self.fc
        self.PRI = 60e-6
        self.num_chirps = 64
        self.M = 64

        # 目标真值 (用于计算误差)
        self.targets_ground_truth = [
            {'angle': -30, 'range': 500, 'vel': 10},
            {'angle': 15, 'range': 1000, 'vel': 20},
            {'angle': 50, 'range': 700, 'vel': 30}
        ]

    def load_data(self):
        # 加载发射数据
        if not os.path.exists('output/transmit_data_chirp_0.npy'):
            raise FileNotFoundError("找不到发射数据，请先运行发射波形生成代码。")
        self.tx_data = np.load('output/transmit_data_chirp_0.npy', allow_pickle=True).item()

        # 加载接收数据
        if not os.path.exists('output/received_data_cube.npy'):
            raise FileNotFoundError("找不到接收数据，请先运行回波生成代码。")
        self.rx_cube = np.load('output/received_data_cube.npy')

        print(f"数据加载成功:")
        print(f"  - 发射波形 Y 维度: {self.tx_data['Y'].shape}")
        print(f"  - 接收立方体 Rx 维度: {self.rx_cube.shape}")

    # ===============================
    # 2. 核心检测逻辑
    # ===============================
    def check_transmit_pattern(self):
        """
        检测1: 发射波束方向图验证
        原理: 计算发射信号的空间协方差矩阵，并扫描方向图。
        验证点: 峰值是否对准 -30, 15, 50 度。
        """
        print("\n[检测 1] 正在验证发射波束方向图...")
        Y = self.tx_data['Y']
        # 计算采样协方差矩阵 R = Y * Y^H
        R_sample = (Y @ Y.conj().T) / Y.shape[1]

        theta_scan = np.linspace(-90, 90, 500)
        pattern = []

        for theta in theta_scan:
            # === 修正开始 ===
            # 原错误代码: 漏了除以 self.lambda_
            # a = np.exp(1j * 2 * np.pi * self.d_spacing() * np.sin(np.deg2rad(theta)) * np.arange(self.M))

            # 修正后的代码: 加上 / self.lambda_
            # 相位 = 2 * pi * (d / lambda) * sin(theta) * n
            phase = 1j * 2 * np.pi * (self.d_spacing() / self.lambda_) * np.sin(np.deg2rad(theta)) * np.arange(self.M)
            a = np.exp(phase).reshape(-1, 1)
            # === 修正结束 ===

            # P(theta) = a^H * R * a
            p = np.abs(a.conj().T @ R_sample @ a)
            pattern.append(p.item())

        pattern = 10 * np.log10(pattern / np.max(pattern))


        # 绘图
        plt.figure(figsize=(10, 5))
        plt.plot(theta_scan, pattern)
        for tgt in self.targets_ground_truth:
            plt.axvline(x=tgt['angle'], color='r', linestyle='--', alpha=0.6, label=f"True {tgt['angle']}°")
        plt.title('Check 1: Transmit Spatial Spectrum')
        plt.xlabel('Angle (deg)')
        plt.ylabel('Power (dB)')
        plt.legend()
        plt.grid(True)
        plt.savefig('output/check_1_tx_pattern.png')
        print("  -> 结果已保存至 output/check_1_tx_pattern.png")

    def check_range_profile(self):
        """
        检测2: 距离维(脉冲压缩)验证
        原理: 使用正交基底和LFM信号构造匹配滤波器 S_ref [cite: 108]。
             对接收信号进行相关处理，寻找峰值。
        验证点: 峰值位置是否对应 500m, 1000m, 700m。
        """
        print("\n[检测 2] 正在验证距离 (快时间脉冲压缩)...")

        # 构造参考信号 S_ref
        # S_ref = S_ortho * LFM
        S = self.tx_data['S']  # (64, 24000)
        LFM = self.tx_data['LFM_ref']  # (24000,)
        S_ref = S * LFM[np.newaxis, :]

        # 取第0个脉冲进行处理
        Rx_pulse_0 = self.rx_cube[:, :, 0]  # (64, 24000)

        # 脉冲压缩 (Matched Filtering)
        # 简单处理：将所有接收通道和发射通道的匹配结果非相干累加
        # Z(t) = IFFT( FFT(Rx) * conj(FFT(S_ref)) )
        # 这里直接用FFT卷积加速
        n_fft = Rx_pulse_0.shape[1] + S_ref.shape[1] - 1
        # 为了速度，截取一段或者直接做相关。这里用频域乘法。

        # 更加简单的验证：仅针对第一个正交波形通道进行匹配
        # 注意：由于使用了MIMO混合矩阵T，所有正交波形都包含目标信息。
        # 我们对所有64个虚拟发射通道的压缩结果求和 [cite: 146]

        range_profile = np.zeros(Rx_pulse_0.shape[1])

        # 选取几个代表性通道加速验证 (全算比较慢)
        for m in range(0, 64, 8):  # 虚拟发射通道
            ref = S_ref[m, :]
            for n in range(0, 64, 8):  # 接收物理通道
                sig = Rx_pulse_0[n, :]
                # 频域匹配滤波
                res = signal.correlate(sig, ref, mode='same', method='fft')
                range_profile += np.abs(res) ** 2

        # 转换坐标轴
        # 峰值对应的索引。注意correlate的'same'模式，零延迟在中心
        # 但对于雷达回波，我们通常只看正半轴。
        # 这里为了简单，直接看绝对索引，需要校准零点。
        # 对于'same'模式，中心点是 len/2。目标延迟是正的。

        # 重新校准：直接使用FFT实现标准脉压
        # Z = IFFT( FFT(Sig) * conj(FFT(Ref)) )
        range_profile = np.zeros(self.tx_data['Y'].shape[1])

        # 仅取一个接收阵元和所有发射波形的非相干和
        sig = Rx_pulse_0[0, :]  # 阵元0
        fft_sig = np.fft.fft(sig)

        for m in range(64):
            ref = S_ref[m, :]
            fft_ref = np.fft.fft(ref)
            # 频域相乘 (对应时域相关)
            pc_res = np.fft.ifft(fft_sig * np.conj(fft_ref))
            range_profile += np.abs(pc_res) ** 2

        # 距离轴
        dist_axis = np.arange(len(range_profile)) * (self.c / (2 * self.Fs))

        # 绘图
        plt.figure(figsize=(10, 5))
        plt.plot(dist_axis, 10 * np.log10(range_profile + 1e-10))

        for tgt in self.targets_ground_truth:
            plt.axvline(x=tgt['range'], color='r', linestyle='--', label=f"True {tgt['range']}m")

        plt.title('Check 2: Range Profile (Pulse Compression)')
        plt.xlabel('Range (m)')
        plt.ylabel('Amplitude (dB)')
        plt.xlim([0, 1500])  # 限制显示范围
        plt.legend()
        plt.grid(True)
        plt.savefig('output/check_2_range_profile.png')
        print("  -> 结果已保存至 output/check_2_range_profile.png")

        # 寻找检测到的峰值并打印误差
        print("  -> 距离误差分析:")
        # 简单峰值搜索
        peaks, _ = signal.find_peaks(range_profile, height=np.max(range_profile) * 0.1, distance=100)
        detected_ranges = dist_axis[peaks]
        for dr in detected_ranges:
            # 寻找最近的真值
            min_err = 1e9
            matched_tgt = None
            for tgt in self.targets_ground_truth:
                err = abs(dr - tgt['range'])
                if err < min_err:
                    min_err = err
                    matched_tgt = tgt
            if min_err < 50:  # 50米门限
                print(f"    检测到目标: {dr:.2f}m (真值: {matched_tgt['range']}m, 误差: {min_err:.2f}m)")

        return range_profile  # 返回供测速使用

    def check_doppler(self):
        """
        检测3: 速度验证
        原理: 提取特定距离门的慢时间数据，进行FFT。
        验证点: 多普勒频率是否对应 10, 20, 30 m/s。
        """
        print("\n[检测 3] 正在验证速度 (慢时间FFT)...")

        # 为了简化，我们已知目标的真值距离，直接去那些距离门取数据
        # 实际雷达中是由检测2得到的峰值索引决定的

        plt.figure(figsize=(10, 5))

        for i, tgt in enumerate(self.targets_ground_truth):
            r_idx = int(tgt['range'] / (self.c / (2 * self.Fs)))

            # 提取慢时间数据: (阵元0, 距离门r_idx, 所有脉冲)
            # 注意：需要进行脉压后的数据提取才能获得最高信噪比，
            # 但为了验证原始相位关系，直接取Raw Data也可以，只要信噪比够。
            # 这里为了严谨，我们取脉压后的数据。

            # 快速重算该距离门的脉压结果随时间的变化
            slow_time_signal = []

            # 我们只需要针对该距离门，计算Rx阵元0与Tx通道0的相关性即可（简化）
            # Z(p) = sum( Rx(t, p) * conj(S_ref(t-tau)) )
            ref_shifted = np.roll(self.tx_data['S'][0] * self.tx_data['LFM_ref'], r_idx)

            for p in range(self.num_chirps):
                rx_snapshot = self.rx_cube[0, :, p]  # 阵元0
                # 取一个快时间切片做相关 (简单的点积近似)
                # 实际上应该用匹配滤波的输出值
                # 这里简化：直接观测回波相位的旋转
                # 必须精确对齐，否则相位会有随机跳变

                # 这种简化验证很难写对，因为MIMO波形复杂。
                # 让我们用更稳健的方法：直接对原始数据的该Range Bin做FFT？
                # 不行，原始数据是宽带扩频的。

                # === 正确方法：基于匹配滤波后的峰值相位 ===
                # 对第p个脉冲做匹配滤波，取峰值点复数值
                rx_p = self.rx_cube[0, :, p]
                # 频域匹配
                pc_val = np.fft.ifft(
                    np.fft.fft(rx_p) * np.conj(np.fft.fft(self.tx_data['S'][0] * self.tx_data['LFM_ref'])))
                slow_time_signal.append(pc_val[r_idx])

            slow_time_signal = np.array(slow_time_signal)

            # 慢时间FFT
            doppler_spec = np.fft.fftshift(np.fft.fft(slow_time_signal))
            freq_axis = np.fft.fftshift(np.fft.fftfreq(self.num_chirps, self.PRI))

            # 换算为速度 v = f * lambda / 2
            vel_axis = freq_axis * self.lambda_ / 2

            # 归一化幅度
            spec_mag = np.abs(doppler_spec)
            spec_mag = spec_mag / np.max(spec_mag)

            plt.plot(vel_axis, spec_mag + i * 1.1, label=f"Target {tgt['range']}m (True {tgt['vel']} m/s)")

            # 找峰值速度
            peak_idx = np.argmax(spec_mag)
            est_vel = vel_axis[peak_idx]
            print(f"    目标({tgt['range']}m): 估计速度 {est_vel:.2f} m/s (真值 {tgt['vel']} m/s)")

        plt.title('Check 3: Doppler/Velocity Spectrum')
        plt.xlabel('Velocity (m/s)')
        plt.ylabel('Normalized Magnitude (Stacked)')
        plt.legend()
        plt.grid(True)
        plt.savefig('output/check_3_velocity.png')
        print("  -> 结果已保存至 output/check_3_velocity.png")

    def d_spacing(self):
        return self.lambda_ / 2


# ===============================
# 3. 运行脚本
# ===============================
if __name__ == "__main__":
    verifier = RadarVerifier()
    try:
        verifier.load_data()
        verifier.check_transmit_pattern()
        verifier.check_range_profile()
        verifier.check_doppler()
        print("\n[完成] 系统检测结束，请查看 output 目录下的图片。")
    except Exception as e:
        print(f"\n[错误] 检测失败: {e}")