import logging
from ultralytics import YOLO
from paddleocr import PaddleOCR
from insightface.app import FaceAnalysis
from app.core.config import settings

logger = logging.getLogger(__name__)

class ModelManager:
    """
    Centralized Model Manager (Singleton) responsible for loading
    and managing all AI model lifecycles (YOLO, PaddleOCR, InsightFace).
    """
    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ModelManager, cls).__new__(cls, *args, **kwargs)
            cls._instance.yolo = None
            cls._instance.paddle_ocr = None
            cls._instance.face_analysis = None
        return cls._instance

    def get_yolo(self) -> YOLO:
        if self.yolo is None:
            logger.info("ModelManager: Loading YOLO model...")
            self.yolo = YOLO(settings.YOLO_MODEL_PATH)
        return self.yolo

    def get_paddle_ocr(self) -> PaddleOCR:
        if self.paddle_ocr is None:
            logger.info("ModelManager: Loading PaddleOCR...")
            # Initialize PaddleOCR (English, standard for license plates)
            self.paddle_ocr = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)
        return self.paddle_ocr

    def get_face_analysis(self) -> FaceAnalysis:
        if self.face_analysis is None:
            logger.info("ModelManager: Loading InsightFace model...")
            self.face_analysis = FaceAnalysis(name=settings.FACE_MODEL_NAME)
            self.face_analysis.prepare(ctx_id=0, det_size=(640, 640))
        return self.face_analysis
