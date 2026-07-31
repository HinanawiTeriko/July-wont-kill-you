本模块采用开源语音识别模型Qwen3-ASR-0.6B模型，在后续硬件升级后可升级为1.7B的模型
采用python 3.12版本
开始前请确保电脑环境中有nvidia的显卡驱动和CUDA
1、pip install -U qwen-asr
2、pip install modelscope
3、modelscope download --model Qwen/Qwen3-ASR-0.6B --local_dir “模型存放地址”