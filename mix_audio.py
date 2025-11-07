import numpy as np
import soundfile as sf
import os
import random
from typing import Tuple, List, Optional


def mix_speech_with_noise(speech_file: str, 
                         noise: np.ndarray, 
                         snr_db: float) -> Tuple[np.ndarray, int]:
    """
    将语音文件与噪声混合到指定信噪比
    
    Args:
        speech_file: 语音文件路径
        noise: 噪声数据数组
        snr_db: 目标信噪比(dB)
    
    Returns:
        mixed_audio: 混合后的音频数据
        sr_speech: 采样率
    """
    try:
        # 读取语音文件
        speech, sr_speech = sf.read(speech_file)
        
        # 处理空音频文件
        if len(speech) == 0:
            return np.array([]), sr_speech
        
        # 随机截取与语音等长的噪声段
        if len(noise) <= len(speech):
            # 如果噪声比语音短，重复噪声
            repeats = (len(speech) // len(noise)) + 1
            noise_extended = np.tile(noise, repeats)
            noise_segment = noise_extended[:len(speech)]
        else:
            start_idx = random.randint(0, len(noise) - len(speech))
            noise_segment = noise[start_idx:start_idx + len(speech)]
        
        # 计算语音和噪声的RMS功率
        speech_power_rms = np.sqrt(np.mean(speech ** 2))
        noise_power_rms = np.sqrt(np.mean(noise_segment ** 2))
        
        # 避免除零错误
        if noise_power_rms == 0:
            return speech, sr_speech
            
        # 计算缩放因子
        target_ratio = 10 ** (snr_db / 20)
        scale_factor = speech_power_rms / (noise_power_rms * target_ratio)
        
        # 调整噪声振幅并混合
        scaled_noise = noise_segment * scale_factor
        mixed_audio = speech + scaled_noise
        
        # 防止削波
        max_limit = 1.0
        min_limit = -1.0
        
        audio_max = mixed_audio.max()
        audio_min = mixed_audio.min()
        
        if audio_max > max_limit or audio_min < min_limit:
            if audio_max >= abs(audio_min):
                reduction_rate = max_limit / audio_max
            else:
                reduction_rate = min_limit / audio_min
            mixed_audio = mixed_audio * reduction_rate
            
        return mixed_audio, sr_speech
        
    except Exception as e:
        print(f"Error processing {speech_file}: {str(e)}")
        # 出错时返回原始语音
        try:
            speech, sr_speech = sf.read(speech_file)
            return speech, sr_speech
        except:
            return np.array([]), 16000  # 默认采样率


def setup_noise_data(noise_files: List[str]) -> List[np.ndarray]:
    """设置噪声数据列表"""
    noise_list = []
    for noise_file in noise_files:
        try:
            noise_data, _ = sf.read(noise_file)
            noise_list.append(noise_data)
        except Exception as e:
            print(f"Error loading noise file {noise_file}: {str(e)}")
    
    return noise_list


def generate_snr_configurations(noise_count: int, 
                              snr_range: range) -> List[Tuple[int, int]]:
    """生成SNR配置列表"""
    configurations = []
    for noise_idx in range(noise_count):
        for snr in snr_range:
            configurations.append((noise_idx, snr))
    return configurations


def process_audio_dataset(input_folder: str,
                         output_folder: str,
                         noise_list: List[np.ndarray],
                         snr_configs: List[Tuple[int, int]],
                         subfolders: List[str]) -> None:
    """处理音频数据集"""
    config_index = 0
    total_configs = len(snr_configs)
    
    for subfolder in subfolders:
        sub_input_path = os.path.join(input_folder, subfolder)
        sub_output_path = os.path.join(output_folder, subfolder)
        
        if not os.path.exists(sub_input_path):
            print(f"Warning: Input path {sub_input_path} does not exist")
            continue
            
        # 遍历所有子目录
        for root, dirs, files in os.walk(sub_input_path):
            for directory in dirs:
                input_dir = os.path.join(root, directory)
                output_dir = os.path.join(sub_output_path, directory)
                os.makedirs(output_dir, exist_ok=True)
                
                # 处理目录中的wav文件
                for filename in os.listdir(input_dir):
                    if filename.lower().endswith(".wav"):
                        input_file = os.path.join(input_dir, filename)
                        output_file = os.path.join(output_dir, filename)
                        
                        # 获取当前配置
                        noise_idx, snr_db = snr_configs[config_index]
                        noise_data = noise_list[noise_idx]
                        
                        # 混合语音和噪声
                        mixed_audio, sample_rate = mix_speech_with_noise(
                            input_file, noise_data, snr_db
                        )
                        
                        # 保存结果
                        if len(mixed_audio) > 0:
                            sf.write(output_file, mixed_audio, sample_rate)
                        
                        # 更新配置索引
                        config_index = (config_index + 1) % total_configs


def main():
    """主函数"""
    # 配置参数
    NOISE_FILES = ["mono_audio_1.wav", "mono_audio_2.wav"]
    AISHELL_FOLDER = r'E:\data_aishell\wav'
    SUBFOLDERS = ['test']
    SNR_RANGE = range(-15, 15)
    
    # 设置输出文件夹
    output_snr = -10  # 可以修改为需要的SNR值
    MIX_OUTPUT_FOLDER = f"wav_{output_snr}db_aishell"
    os.makedirs(MIX_OUTPUT_FOLDER, exist_ok=True)
    
    # 加载噪声数据
    print("Loading noise files...")
    noise_list = setup_noise_data(NOISE_FILES)
    if not noise_list:
        print("Error: No noise files loaded successfully")
        return
    
    # 生成SNR配置
    snr_configs = generate_snr_configurations(len(noise_list), SNR_RANGE)
    print(f"Generated {len(snr_configs)} SNR configurations")
    
    # 处理数据集
    print("Processing audio dataset...")
    process_audio_dataset(
        AISHELL_FOLDER,
        MIX_OUTPUT_FOLDER,
        noise_list,
        snr_configs,
        SUBFOLDERS
    )
    
    print("Audio mixing completed!")


if __name__ == "__main__":
    main()