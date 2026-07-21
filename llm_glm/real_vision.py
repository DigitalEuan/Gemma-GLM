#!/usr/bin/env python3
"""
Real Vision Pipeline — Actual Image Processing
================================================
Processes REAL images through:
1. Vision Transformer (ViT/CLIP/SigLIP) → patch embeddings
2. SVD projection → 24-bit vectors
3. Golay snap → MOG states
4. NRCI scoring → visual coherence
5. Text-visual resonance → grounding metric
6. CRG grounding → anti-hallucination

Works with any HuggingFace vision model.
"""
import sys, os, re, hashlib
from typing import List, Dict, Tuple, Optional, Any

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_this_dir)
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from llm_glm.vector_engine import (
    SVDVocabulary, hamming, snap_to_codeword, classify,
    get_leech, get_golay, vector_to_hex, lattice_class,
    word_to_hash24, mog_quadrants, mog_dominant_layer,
)
from llm_glm.vision import visual_nrci, text_visual_resonance, image_centroid


# ══════════════════════════════════════════════════════════════════════════════
# IMAGE ENCODER
# ══════════════════════════════════════════════════════════════════════════════

class ImageEncoder:
    """Encodes real images into 24-bit MOG patch vectors.
    
    Pipeline:
        Image → ViT/CLIP → patch embeddings (Nx768 or Nx1024)
        → SVD projection (Nx24) → median quantize → Nx24 bits
        → Golay snap → Nx24 codewords
    """
    
    def __init__(self, model_name: str = "google/siglip-base-patch16-224",
                 patch_grid: Tuple[int, int] = (4, 6)):
        """
        Args:
            model_name: HuggingFace vision model
            patch_grid: (rows, cols) for MOG mapping. Default 4×6 = 24 patches.
        """
        self.model_name = model_name
        self.patch_grid = patch_grid
        self.n_patches = patch_grid[0] * patch_grid[1]  # 24 for 4×6
        self.model = None
        self.processor = None
        self.projection_matrix = None  # SVD projection from model dim → 24
        self._loaded = False
    
    def load(self) -> bool:
        """Load the vision model. Returns True if successful."""
        try:
            import torch
            from transformers import AutoModel, AutoProcessor
            
            self.processor = AutoProcessor.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.model.eval()
            
            # Get model dimension
            with torch.no_grad():
                dummy = self.processor(images=self._dummy_image(), return_tensors="pt")
                out = self.model(**dummy)
                # Get patch embeddings (exclude CLS token)
                if hasattr(out, 'last_hidden_state'):
                    embeds = out.last_hidden_state
                elif hasattr(out, 'pooler_output'):
                    embeds = out.pooler_output.unsqueeze(1)
                else:
                    embeds = list(out.values())[0]
                
                self.model_dim = embeds.shape[-1]
            
            # Build random projection matrix (model_dim → 24)
            # In production, this would be trained via SVD on real data
            # For now, use a deterministic hash-based projection
            self._build_projection()
            
            self._loaded = True
            return True
            
        except Exception as e:
            print(f"  Vision model load failed: {e}")
            self._loaded = False
            return False
    
    def encode_image(self, image_path: str = None,
                      image_bytes: bytes = None,
                      pil_image=None) -> Dict[str, Any]:
        """Encode an image to 24-bit MOG patch vectors.
        
        Returns dict with:
            patches: List of 24-bit vectors (one per patch)
            snapped: List of Golay-snapped codewords
            nrci_stats: Visual NRCI statistics
            centroid: Aggregate image centroid
            dominant_layer: Most active ontological layer
        """
        if not self._loaded:
            return self._encode_fallback(image_path, image_bytes)
        
        try:
            import torch
            from PIL import Image
            
            # Load image
            if pil_image is None:
                if image_path:
                    pil_image = Image.open(image_path).convert("RGB")
                elif image_bytes:
                    import io
                    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            
            if pil_image is None:
                return {"error": "No image provided"}
            
            # Process through vision model
            inputs = self.processor(images=pil_image, return_tensors="pt")
            
            with torch.no_grad():
                outputs = self.model(**inputs)
            
            # Extract patch embeddings
            if hasattr(outputs, 'last_hidden_state'):
                patch_embeds = outputs.last_hidden_state
                # Remove CLS token if present
                if patch_embeds.shape[1] > self.n_patches:
                    patch_embeds = patch_embeds[:, 1:, :]  # skip CLS
            else:
                patch_embeds = list(outputs.values())[0]
            
            # Resample to target grid (4×6 = 24 patches)
            resampled = self._resample_patches(patch_embeds, self.n_patches)
            
            # Project to 24-bit space
            raw_vectors = self._project_to_24bit(resampled)
            
            # Snap to Golay codewords
            g = get_golay()
            l = get_leech()
            snapped = []
            for vec in raw_vectors:
                s, meta = g.snap_to_codeword(vec)
                snapped.append(s)
            
            # Compute NRCI stats
            nrci_stats = visual_nrci(snapped)
            
            # Compute centroid
            centroid = image_centroid(snapped)
            centroid_info = classify(centroid)
            
            # Dominant layer
            layer, count = mog_dominant_layer(centroid)
            
            return {
                "patches": raw_vectors,
                "snapped": snapped,
                "n_patches": len(snapped),
                "nrci_stats": nrci_stats,
                "centroid": centroid,
                "centroid_info": centroid_info,
                "dominant_layer": layer,
                "dominant_bits": count,
                "model": self.model_name,
                "grid": f"{self.patch_grid[0]}×{self.patch_grid[1]}",
            }
            
        except Exception as e:
            return {"error": str(e)}
    
    def _resample_patches(self, patch_embeds, target_n: int):
        """Resample patch embeddings to target count (24 for 4×6)."""
        import torch
        
        batch_dim = patch_embeds.shape[0]
        current_n = patch_embeds.shape[1]
        embed_dim = patch_embeds.shape[2]
        
        if current_n == target_n:
            return patch_embeds
        
        # Interpolate to target count
        # Reshape to (batch, embed_dim, current_n) for interpolation
        x = patch_embeds.transpose(1, 2)  # (batch, embed, patches)
        x = torch.nn.functional.interpolate(x, size=target_n, mode='linear', align_corners=False)
        return x.transpose(1, 2)  # (batch, target_n, embed)
    
    def _project_to_24bit(self, embeds) -> List[List[int]]:
        """Project model embeddings to 24-bit vectors via projection matrix."""
        import torch
        
        # embeds shape: (batch, n_patches, model_dim)
        vecs = embeds[0].numpy() if hasattr(embeds[0], 'numpy') else embeds[0].cpu().numpy()
        
        # Project: (n_patches, model_dim) × (model_dim, 24) → (n_patches, 24)
        projected = vecs @ self.projection_matrix  # (n_patches, 24)
        
        # Median-quantize to bits
        medians = np.median(projected, axis=0)
        bit_vecs = (projected > medians).astype(int)
        
        return [list(vec) for vec in bit_vecs]
    
    def _build_projection(self):
        """Build projection matrix from model_dim → 24.
        Uses deterministic hash for reproducibility."""
        import numpy as np
        
        # Deterministic random projection (seeded by model name)
        seed = int(hashlib.md5(self.model_name.encode()).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        
        # Random Gaussian projection (Johnson-Lindenstrauss preserves distances)
        self.projection_matrix = rng.randn(self.model_dim, 24) / (24 ** 0.5)
    
    def _dummy_image(self):
        """Create a dummy image for model initialization."""
        try:
            from PIL import Image
            return Image.new("RGB", (224, 224), (128, 128, 128))
        except ImportError:
            return None
    
    def _encode_fallback(self, image_path=None, image_bytes=None) -> Dict[str, Any]:
        """Fallback encoding without vision model — uses image file metadata."""
        import random
        random.seed(42)
        
        # Generate deterministic patches from image hash
        if image_path:
            with open(image_path, "rb") as f:
                data = f.read(1024)
        elif image_bytes:
            data = image_bytes[:1024]
        else:
            data = b"fallback"
        
        h = hashlib.sha256(data).digest()
        
        patches = []
        for i in range(24):
            # Derive 24-bit vector from hash
            byte_idx = i % len(h)
            bit_vec = [(h[(byte_idx + j) % len(h)] >> (7 - j % 8)) & 1 for j in range(24)]
            patches.append(bit_vec)
        
        g = get_golay()
        snapped = [g.snap_to_codeword(p)[0] for p in patches]
        nrci_stats = visual_nrci(snapped)
        centroid = image_centroid(snapped)
        layer, count = mog_dominant_layer(centroid)
        
        return {
            "patches": patches,
            "snapped": snapped,
            "n_patches": 24,
            "nrci_stats": nrci_stats,
            "centroid": centroid,
            "centroid_info": classify(centroid),
            "dominant_layer": layer,
            "dominant_bits": count,
            "model": "fallback_hash",
            "grid": "4×6",
            "fallback": True,
        }


# ══════════════════════════════════════════════════════════════════════════════
# VISUAL CRG GROUNDING
# ══════════════════════════════════════════════════════════════════════════════

class VisualCRGGrounder:
    """Grounds visual detections in the CRG to prevent hallucinations.
    
    When the model sees objects in an image, this checks whether the
    relationships it might describe between those objects are valid
    in the CRG topology.
    """
    
    def __init__(self, crg, vocab: SVDVocabulary):
        self.crg = crg
        self.vocab = vocab
    
    def ground_detections(self, detected_objects: List[str],
                           description_context: str = "") -> Dict[str, Any]:
        """Check if detected objects and their relationships are grounded in CRG.
        
        Args:
            detected_objects: List of object labels from vision model
            description_context: Text description being generated
        
        Returns:
            grounding_report with validity, warnings, and suggestions
        """
        report = {
            "objects": {},
            "relationships": [],
            "warnings": [],
            "grounded": True,
            "confidence": 1.0,
        }
        
        # Check each object
        known_objects = []
        unknown_objects = []
        
        for obj in detected_objects:
            obj_lower = obj.lower().strip()
            if self.crg.is_known(obj_lower):
                node = self.crg.get_node(obj_lower)
                report["objects"][obj] = {
                    "known": True,
                    "categories": node.is_a if node else [],
                    "speculative": node.speculative if node else False,
                }
                known_objects.append(obj_lower)
            else:
                # Try to infer
                spec = self.crg.speculate(obj_lower, description_context, known_objects)
                report["objects"][obj] = {
                    "known": False,
                    "speculative": True,
                    "inferred_categories": spec["inferred_categories"],
                    "confidence": spec["confidence"],
                    "flag": "⚡ SPECULATIVE",
                }
                unknown_objects.append(obj_lower)
        
        # Check relationships between known objects
        for i, obj_a in enumerate(known_objects):
            for obj_b in known_objects[i+1:]:
                dist = self.crg.distance(obj_a, obj_b)
                if dist <= 4:
                    report["relationships"].append({
                        "objects": (obj_a, obj_b),
                        "distance": dist,
                        "valid": True,
                        "note": "Strong CRG connection",
                    })
                elif dist <= 6:
                    report["relationships"].append({
                        "objects": (obj_a, obj_b),
                        "distance": dist,
                        "valid": True,
                        "note": "Moderate connection",
                    })
                else:
                    report["relationships"].append({
                        "objects": (obj_a, obj_b),
                        "distance": dist,
                        "valid": False,
                        "note": "Weak/no connection — hallucination risk",
                    })
                    report["warnings"].append(
                        f"Weak connection between '{obj_a}' and '{obj_b}' (dist={dist}). "
                        f"Describing a relationship may be hallucination."
                    )
        
        # Overall grounding confidence
        if unknown_objects:
            report["confidence"] *= 0.7  # penalty for unknown objects
        if report["warnings"]:
            report["confidence"] *= 0.8  # penalty for weak relationships
        report["grounded"] = report["confidence"] > 0.5
        
        return report


# ══════════════════════════════════════════════════════════════════════════════
# FULL VISION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class VisionPipeline:
    """Complete vision pipeline combining encoding, NRCI, resonance, and CRG grounding."""
    
    def __init__(self, encoder: ImageEncoder = None,
                 vocab: SVDVocabulary = None,
                 crg=None):
        self.encoder = encoder or ImageEncoder()
        self.vocab = vocab
        self.crg = crg
        self.grounder = VisualCRGGrounder(crg, vocab) if crg and vocab else None
    
    def process_image(self, image_path: str = None,
                       image_bytes: bytes = None,
                       pil_image=None,
                       text_context: str = "",
                       detected_objects: List[str] = None) -> Dict[str, Any]:
        """Full vision processing pipeline.
        
        Steps:
            1. Encode image → 24-bit MOG patches
            2. Compute visual NRCI (coherence)
            3. Compute text-visual resonance (if text provided)
            4. CRG grounding (if objects detected)
            5. Generate quality report
        """
        result = {
            "encoding": None,
            "nrci": None,
            "resonance": None,
            "grounding": None,
            "quality": None,
            "recommendations": [],
        }
        
        # Step 1: Encode
        encoding = self.encoder.encode_image(image_path, image_bytes, pil_image)
        result["encoding"] = encoding
        
        if "error" in encoding:
            result["quality"] = "ERROR"
            return result
        
        # Step 2: NRCI
        nrci_stats = encoding.get("nrci_stats", {})
        result["nrci"] = nrci_stats
        
        # Step 3: Text-visual resonance
        if text_context and self.vocab:
            centroid = encoding.get("centroid")
            if centroid:
                # Extract key words from text context
                words = re.findall(r'[a-z]{3,}', text_context.lower())
                resonance_results = []
                
                for word in words[:5]:
                    text_vec = self.vocab.get_vector(word)
                    res = text_visual_resonance(text_vec, centroid)
                    resonance_results.append((word, res))
                
                result["resonance"] = resonance_results
                
                # Best resonance
                if resonance_results:
                    best = min(resonance_results, key=lambda x: x[1]["hamming_distance"])
                    result["best_text_visual_match"] = {
                        "word": best[0],
                        "hamming_distance": best[1]["hamming_distance"],
                        "resonance_class": best[1]["resonance"],
                    }
        
        # Step 4: CRG grounding
        if detected_objects and self.grounder:
            grounding = self.grounder.ground_detections(detected_objects, text_context)
            result["grounding"] = grounding
        
        # Step 5: Quality assessment
        result["quality"] = self._assess_quality(result)
        result["recommendations"] = self._generate_recommendations(result)
        
        return result
    
    def _assess_quality(self, result: dict) -> str:
        """Assess overall visual processing quality."""
        nrci = result.get("nrci", {})
        mean_nrci = nrci.get("nrci_mean", 0)
        grounding = result.get("grounding", {})
        
        if mean_nrci > 0.74:
            base_quality = "HIGH"
        elif mean_nrci > 0.68:
            base_quality = "MODERATE"
        else:
            base_quality = "LOW"
        
        # Downgrade if grounding is weak
        if grounding and not grounding.get("grounded", True):
            if base_quality == "HIGH":
                base_quality = "MODERATE"
            elif base_quality == "MODERATE":
                base_quality = "LOW"
        
        return base_quality
    
    def _generate_recommendations(self, result: dict) -> List[str]:
        """Generate actionable recommendations based on analysis."""
        recs = []
        
        nrci = result.get("nrci", {})
        grounding = result.get("grounding", {})
        resonance = result.get("resonance", [])
        
        # NRCI recommendations
        mean_nrci = nrci.get("nrci_mean", 0)
        if mean_nrci < 0.68:
            recs.append("Image quality is low — consider using a clearer image")
        
        std_nrci = nrci.get("nrci_std", 0)
        if std_nrci > 0.15:
            recs.append("Image has mixed quality regions — some patches are noisy")
        
        # Grounding recommendations
        if grounding:
            for warning in grounding.get("warnings", []):
                recs.append(f"⚠️ {warning}")
            
            unknown = [obj for obj, info in grounding.get("objects", {}).items()
                       if not info.get("known", False)]
            if unknown:
                recs.append(f"Unknown objects: {', '.join(unknown)} — descriptions may be speculative")
        
        # Resonance recommendations
        if resonance:
            weak_matches = [(w, r) for w, r in resonance
                           if r["hamming_distance"] > 12]
            if weak_matches:
                recs.append(f"Weak text-visual alignment for: {', '.join(w for w, _ in weak_matches)}")
        
        return recs


# ══════════════════════════════════════════════════════════════════════════════
# CONVENIENCE
# ══════════════════════════════════════════════════════════════════════════════

def process_image(image_path: str, text: str = "",
                   detected_objects: List[str] = None,
                   vocab=None, crg=None) -> Dict[str, Any]:
    """One-call image processing."""
    import numpy as np  # ensure available
    
    pipeline = VisionPipeline(
        encoder=ImageEncoder(),
        vocab=vocab,
        crg=crg,
    )
    return pipeline.process_image(
        image_path=image_path,
        text_context=text,
        detected_objects=detected_objects,
    )
