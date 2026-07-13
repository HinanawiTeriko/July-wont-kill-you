import torch
from qwen_asr import Qwen3ASRModel


class ASREngine:
    """Qwen3-ASR 语音识别引擎，供决策岗位等模块直接调用。"""

    def __init__(
        self,
        model_path: str = "/home/catking/July-wont-kill-you/ASR_model/model",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_inference_batch_size: int = 32,
        max_new_tokens: int = 256,
    ):
        """
        初始化 ASR 引擎并加载模型。

        Args:
            model_path:           模型存放地址
            device:               推理设备，例如 "cuda:0" 或 "cpu"
            dtype:                模型精度，默认 bfloat16
            max_inference_batch_size: 推理批大小上限，-1 表示不限制
            max_new_tokens:       最大生成 token 数，长音频可适当调大
        """
        self._model = Qwen3ASRModel.from_pretrained(
            model_path,
            dtype=dtype,
            device_map=device,
            max_inference_batch_size=max_inference_batch_size,
            max_new_tokens=max_new_tokens,
        )

    def transcribe(self, audio_path: str, language: str = "Chinese") -> str:
        """
        对给定音频文件进行语音识别，返回纯文本字符串。

        Args:
            audio_path: 语音文件地址（wav 等格式）
            language:   语言标识，如 "Chinese", "English"

        Returns:
            识别结果文本。若模型返回空结果则返回空字符串。
        """
        results = self._model.transcribe(audio=audio_path, language=language)
        if not results:
            return ""
        return results[0].text

    def transcribe_with_meta(self, audio_path: str, language: str = "Chinese"):
        """
        对给定音频文件进行语音识别，返回完整的 Result 对象。
        当调用方需要语言标签等额外信息时使用。

        Args:
            audio_path: 语音文件地址
            language:   语言标识

        Returns:
            模型返回的 Result 对象（包含 .text, .language 等字段），
            若结果为空则返回 None。
        """
        results = self._model.transcribe(audio=audio_path, language=language)
        if not results:
            return None
        return results[0]


# ---------------------------------------------------------------------------
# 使用示例
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    engine = ASREngine(
        model_path="/home/catking/July-wont-kill-you/ASR_model/model",
    )

    text = engine.transcribe("testdata.wav", language="Chinese")
    print(text)
