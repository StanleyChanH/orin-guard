"""
Orin-Guard 双目立体安防系统 - 人脸识别模块

本模块实现基于 FaceNet 的人脸检测与识别，包括：
- MTCNN 人脸检测
- InceptionResnetV1 特征提取
- CUDA 加速推理
- 人脸注册与匹配
- 余弦相似度计算

仅在左眼图像上进行人脸识别 (节省 50% 算力)
"""

import cv2
import logging
import numpy as np
import pickle
import torch
from pathlib import Path
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass

from facenet_pytorch import MTCNN, InceptionResnetV1
from scipy.spatial.distance import cosine

from src.config import face as face_config

logger = logging.getLogger(__name__)


@dataclass
class FaceResult:
    """人脸检测结果"""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    name: str
    embedding: Optional[np.ndarray] = None
    distance: Optional[float] = None  # 与最匹配人脸的相似度距离


class FaceRecognizer:
    """
    人脸识别器

    使用 MTCNN 进行人脸检测，
    使用 InceptionResnetV1 (FaceNet) 进行人脸特征提取和识别。
    """

    def __init__(
        self,
        device: str = "cuda:0",
        similarity_threshold: float = 0.4,
        faces_dir: str = "/app/data/faces"
    ):
        """
        初始化人脸识别器

        Args:
            device: 计算设备 (cuda:0 或 cpu)
            similarity_threshold: 相似度阈值 (0-1，越小越严格)
            faces_dir: 人脸数据存储目录
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.similarity_threshold = similarity_threshold
        self.faces_dir = Path(faces_dir)

        # 确保 CUDA 可用
        if device.startswith("cuda") and not torch.cuda.is_available():
            print(f"[警告] CUDA 不可用，回退到 CPU")
            self.device = torch.device("cpu")

        # 初始化 MTCNN (人脸检测)
        self.mtcnn = MTCNN(
            device=str(self.device),
            thresholds=list(face_config.mtcnn_thresholds),
            keep_all=True
        )

        # 初始化 InceptionResnetV1 (特征提取)
        # 使用预训练的 vggface2 模型
        self.resnet = InceptionResnetV1(pretrained='vggface2').to(self.device)
        self.resnet.eval()

        # 已知人脸库 {name: [embeddings]} - 支持一个人多张照片
        self.known_faces: Dict[str, List[np.ndarray]] = {}

        # 加载已保存的人脸库
        self._load_known_faces()

        logger.info(f"设备: {self.device}")
        logger.info(f"相似度阈值: {self.similarity_threshold}")
        logger.info(f"已注册 {len(self.known_faces)} 人")

    def _load_known_faces(self):
        """从文件加载已知人脸库（兼容旧格式）"""
        faces_file = self.faces_dir / "known_faces.pkl"

        if faces_file.exists():
            try:
                with open(faces_file, 'rb') as f:
                    data = pickle.load(f)

                # 兼容旧格式：{name: embedding} -> 新格式：{name: [embeddings]}
                for name, value in data.items():
                    if isinstance(value, np.ndarray):
                        # 旧格式：单个 embedding，转换为列表
                        self.known_faces[name] = [value]
                        logger.info(f"转换旧格式数据: {name}")
                    elif isinstance(value, list):
                        # 新格式：已经是列表
                        self.known_faces[name] = value

                logger.info(f"已加载 {len(self.known_faces)} 个已知人脸")
            except Exception as e:
                print(f"[警告] 加载人脸库失败: {e}")
                self.known_faces = {}

    def _save_known_faces(self):
        """保存已知人脸库到文件"""
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        faces_file = self.faces_dir / "known_faces.pkl"

        try:
            with open(faces_file, 'wb') as f:
                pickle.dump(self.known_faces, f)
        except Exception as e:
            logger.error(f" 保存人脸库失败: {e}")

    def detect(self, frame: np.ndarray) -> List[FaceResult]:
        """
        检测图像中的人脸

        Args:
            frame: BGR 图像

        Returns:
            List[FaceResult]: 人脸检测结果列表
        """
        # MTCNN 期望 RGB 输入
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 检测人脸（注意：新版本 facenet-pytorch 不再支持 return_prob 参数）
        boxes = self.mtcnn.detect(frame_rgb)

        if boxes is None:
            return []

        results = []
        # 直接迭代 boxes
        for box in boxes:
            try:
                # 尝试获取坐标 - 处理各种可能的格式
                if hasattr(box, 'flatten'):
                    coords = box.flatten()
                    if len(coords) >= 4:
                        x1, y1, x2, y2 = int(float(coords[0])), int(float(coords[1])), int(float(coords[2])), int(float(coords[3]))
                        results.append(FaceResult(
                            bbox=(x1, y1, x2, y2),
                            confidence=1.0,
                            name="Unknown"
                        ))
                elif isinstance(box, (list, tuple)) and len(box) >= 4:
                    x1, y1, x2, y2 = [int(float(c)) for c in box[:4]]
                    results.append(FaceResult(
                        bbox=(x1, y1, x2, y2),
                        confidence=1.0,
                        name="Unknown"
                    ))
            except (IndexError, TypeError, ValueError) as e:
                logger.warning(f"跳过无效的边界框: {box}, 错误: {e}")
                continue

        return results

    def extract_embedding(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        提取人脸特征向量

        Args:
            frame: BGR 图像
            bbox: 人脸边界框 (x1, y1, x2, y2)

        Returns:
            Optional[np.ndarray]: 特征向量 (512维)，失败返回 None
        """
        x1, y1, x2, y2 = bbox

        # 裁剪人脸
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            return None

        # 转换为 RGB
        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # MTCNN 对齐和裁剪
        face_aligned = self.mtcnn(face_rgb)

        if face_aligned is None:
            return None

        # 移到 GPU
        face_aligned = face_aligned.to(self.device)

        # 提取特征
        with torch.no_grad():
            embedding = self.resnet(face_aligned).cpu().numpy()[0]

        return embedding

    def register(self, frame: np.ndarray, name: str) -> bool:
        """
        注册人脸（支持一个人多张不同角度的照片）

        Args:
            frame: BGR 图像
            name: 人脸名称

        Returns:
            bool: 注册是否成功
        """
        # 检测人脸
        faces = self.detect(frame)

        if len(faces) == 0:
            print(f"[注册失败] 未检测到人脸")
            return False

        if len(faces) > 1:
            print(f"[注册失败] 检测到多张人脸，请保持单人")
            return False

        face_result = faces[0]
        bbox = face_result.bbox

        # 提取特征
        embedding = self.extract_embedding(frame, bbox)

        if embedding is None:
            print(f"[注册失败] 特征提取失败")
            return False

        # 保存到人脸库（支持一个人多张照片）
        if name not in self.known_faces:
            self.known_faces[name] = []

        self.known_faces[name].append(embedding)
        photo_count = len(self.known_faces[name])

        self._save_known_faces()

        logger.info(f"注册成功: {name} (第 {photo_count} 张照片)")

        # 保存人脸图像（带编号）
        self._save_face_image(frame, bbox, name, photo_count)

        return True

    def _save_face_image(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], name: str, photo_num: int = 1):
        """
        保存人脸图像（支持多张照片）

        Args:
            frame: 原始帧
            bbox: 边界框
            name: 人脸名称
            photo_num: 照片编号
        """
        self.faces_dir.mkdir(parents=True, exist_ok=True)

        x1, y1, x2, y2 = bbox
        face_img = frame[y1:y2, x1:x2]

        # 保存图像（带编号）
        img_path = self.faces_dir / f"{name}_{photo_num}.jpg"
        cv2.imwrite(str(img_path), face_img)

    def recognize(self, frame: np.ndarray) -> List[FaceResult]:
        """
        识别图像中的人脸

        Args:
            frame: BGR 图像

        Returns:
            List[FaceResult]: 人脸识别结果列表
        """
        # 检测人脸
        faces = self.detect(frame)

        if len(faces) == 0:
            return []

        # 对每个检测到的人脸进行识别
        for face_result in faces:
            # 提取特征
            embedding = self.extract_embedding(frame, face_result.bbox)

            if embedding is None:
                continue

            face_result.embedding = embedding

            # 与已知人脸比对（支持一个人多张照片）
            if len(self.known_faces) > 0:
                best_match = "Unknown"
                min_distance = float('inf')

                for name, embeddings_list in self.known_faces.items():
                    # 与这个人的所有照片比对，取最相似的结果
                    for known_emb in embeddings_list:
                        # 计算余弦距离 (0-1，越小越相似)
                        dist = cosine(embedding, known_emb)

                        if dist < min_distance:
                            min_distance = dist
                            best_match = name

                # 判断是否匹配
                if min_distance < self.similarity_threshold:
                    face_result.name = best_match
                    face_result.distance = min_distance
                    logger.info(f"识别为 {best_match}，相似度距离: {min_distance:.3f} (阈值: {self.similarity_threshold})")
                else:
                    face_result.name = "Unknown"
                    face_result.distance = min_distance
                    logger.info(f"识别为 Unknown，最小距离: {min_distance:.3f} (阈值: {self.similarity_threshold})")

        return faces

    def annotate_faces(self, frame: np.ndarray, faces: List[FaceResult]) -> np.ndarray:
        """
        在帧上标注人脸识别结果

        Args:
            frame: 输入帧
            faces: 人脸识别结果列表

        Returns:
            np.ndarray: 标注后的帧
        """
        annotated = frame.copy()

        for face in faces:
            x1, y1, x2, y2 = face.bbox

            # 根据识别结果选择颜色
            if face.name == "Unknown":
                color = (0, 0, 255)  # 红色 (陌生人)
            else:
                color = (0, 255, 0)  # 绿色 (已知)

            # 绘制边界框
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # 准备标签
            label = face.name
            if face.distance is not None and face.name != "Unknown":
                label += f" ({face.distance:.2f})"

            # 标签背景
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - text_h - 10),
                (x1 + text_w + 10, y1),
                color,
                -1
            )

            # 标签文字
            cv2.putText(
                annotated, label, (x1 + 5, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )

        return annotated

    def get_known_names(self) -> List[str]:
        """
        获取已注册的人名列表

        Returns:
            List[str]: 人名列表
        """
        return list(self.known_faces.keys())

    def remove_face(self, name: str) -> bool:
        """
        删除已注册的人脸（包括所有照片）

        Args:
            name: 人脸名称

        Returns:
            bool: 删除是否成功
        """
        if name in self.known_faces:
            del self.known_faces[name]
            self._save_known_faces()

            # 删除所有相关的图像文件
            for img_path in self.faces_dir.glob(f"{name}_*.jpg"):
                img_path.unlink()

            # 也删除旧格式的图像文件（兼容性）
            old_img_path = self.faces_dir / f"{name}.jpg"
            if old_img_path.exists():
                old_img_path.unlink()

            photo_count = len(self.known_faces.get(name, []))
            print(f"[删除成功] {name} (共 {photo_count} 张照片)")
            return True
        else:
            print(f"[删除失败] 人脸不存在: {name}")
            return False


def create_face_recognizer() -> FaceRecognizer:
    """
    工厂函数: 根据配置创建人脸识别器

    Returns:
        FaceRecognizer: 人脸识别器实例
    """
    return FaceRecognizer(
        device=face_config.device,
        similarity_threshold=face_config.similarity_threshold,
        faces_dir=face_config.faces_dir
    )
