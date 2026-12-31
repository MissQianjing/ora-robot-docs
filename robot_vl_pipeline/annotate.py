"""Replace QAProvider to connect a VLM. No external service is called by default."""
from abc import ABC,abstractmethod

class QAProvider(ABC):
    @abstractmethod
    def generate(self,episode,segment,observations):
        """Return QA objects with question, answer, evidence_frame_ids, review_status."""
        raise NotImplementedError

class ProvidedQA(QAProvider):
    """Reuse annotations supplied in the episode manifest."""
    def generate(self,episode,segment,observations):
        return [q for q in episode.get("qa",[]) if q.get("segment_id")==segment["segment_id"]]

class VLMProvider(QAProvider):
    def generate(self,episode,segment,observations):
        raise NotImplementedError("Connect a VLM in this provider; implement prompts, evidence references and review first")
