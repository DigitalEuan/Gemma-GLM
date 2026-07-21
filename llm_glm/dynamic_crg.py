#!/usr/bin/env python3
"""
Dynamic CRG — Self-Growing Semantic Graph
===========================================
The CRG starts with the static taxonomy and GROWS when it encounters
unknown words. It uses multiple signals to infer semantic placement:

1. Context co-occurrence — words appearing near known words get linked
2. Morphological hints — suffixes/prefixes suggest category
3. Definitional grounding — if a definition is available, extract keywords
4. Speculative entries — clearly flagged with confidence scores

Every dynamic entry is marked as SPECULATIVE until confirmed.
The graph persists and improves over time.
"""
import re, json, os, time, hashlib
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict


class CRGNode:
    """A node in the Concept Relation Graph."""
    __slots__ = ("word", "is_a", "related", "source", "confidence",
                 "speculative", "first_seen", "last_seen", "hit_count",
                 "context_examples")
    
    def __init__(self, word: str, is_a: List[str] = None, related: List[str] = None,
                 source: str = "static", confidence: float = 1.0,
                 speculative: bool = False):
        self.word = word
        self.is_a = is_a or []
        self.related = related or []
        self.source = source            # "static", "inferred", "co-occurrence", "morphological"
        self.confidence = confidence    # 0.0 to 1.0
        self.speculative = speculative
        self.first_seen = time.time()
        self.last_seen = time.time()
        self.hit_count = 0
        self.context_examples: List[str] = []
    
    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "is_a": self.is_a,
            "related": self.related,
            "source": self.source,
            "confidence": self.confidence,
            "speculative": self.speculative,
            "hit_count": self.hit_count,
            "context_examples": self.context_examples[-3:],  # last 3
        }
    
    @classmethod
    def from_dict(cls, d: dict) -> "CRGNode":
        node = cls(d["word"], d.get("is_a", []), d.get("related", []),
                    d.get("source", "static"), d.get("confidence", 1.0),
                    d.get("speculative", False))
        node.hit_count = d.get("hit_count", 0)
        node.context_examples = d.get("context_examples", [])
        return node


class DynamicCRG:
    """Self-growing Concept Relation Graph.
    
    Starts with a static taxonomy. When it encounters unknown words,
    it infers semantic placement using multiple signals and marks
    entries as SPECULATIVE until confirmed by repeated exposure.
    """
    
    # Morphological hints: suffix/prefix → likely category
    MORPHOLOGY = {
        # Physics
        "tion": ["process", "phenomenon"],
        "sion": ["process", "phenomenon"],
        "tron": ["particle"],
        "on": ["particle", "quantity"],
        "ism": ["concept", "theory"],
        "ics": ["discipline", "theory"],
        "ity": ["property", "quantity"],
        "ness": ["property"],
        "ment": ["process", "result"],
        "ure": ["process", "structure"],
        "ance": ["property", "process"],
        "ence": ["property", "process"],
        # Math
        "al": ["mathematical"],
        "ic": ["mathematical", "property"],
        "oid": ["mathematical", "structure"],
        "gram": ["mathematical", "symbol"],
        # Biology
        "ase": ["enzyme", "protein"],
        "ose": ["sugar", "molecule"],
        "ide": ["molecule", "compound"],
        "ogen": ["protein", "molecule"],
        "cyte": ["cell"],
        # General
        "er": ["entity", "agent"],
        "or": ["entity", "agent"],
        "ist": ["entity", "person"],
        "ology": ["discipline", "study"],
        "ography": ["discipline", "study"],
        "scape": ["scene", "landscape"],
    }
    
    # Category keywords from definitions
    CATEGORY_KEYWORDS = {
        "particle": ["particle", "subatomic", "quantum", "fermion", "boson", "quark", "lepton"],
        "force": ["force", "interaction", "mediates", "carrier", "gauge"],
        "property": ["property", "intrinsic", "characteristic", "attribute", "quality"],
        "mathematical": ["mathematical", "equation", "formula", "theorem", "proof", "algebra"],
        "structure": ["structure", "arrangement", "organization", "pattern", "lattice"],
        "process": ["process", "mechanism", "transformation", "change", "reaction"],
        "phenomenon": ["phenomenon", "effect", "observation", "manifestation"],
        "concept": ["concept", "idea", "notion", "abstraction", "framework"],
        "quantity": ["quantity", "measure", "amount", "value", "magnitude"],
        "entity": ["entity", "object", "thing", "being", "creature"],
        "discipline": ["discipline", "study", "field", "science", "branch"],
        "emotion": ["emotion", "feeling", "sentiment", "mood", "affect"],
        "character": ["character", "person", "protagonist", "figure", "role"],
        "beat": ["beat", "moment", "turning", "inciting", "climax", "resolution"],
        "element": ["element", "component", "part", "aspect", "feature"],
    }
    
    def __init__(self, persistence_path: Optional[str] = None):
        self.nodes: Dict[str, CRGNode] = {}
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)  # word -> set of connected words
        self.co_occurrence: Dict[Tuple[str, str], int] = defaultdict(int)  # (word1, word2) -> count
        self.persistence_path = persistence_path
        
        # Stats
        self.stats = {
            "static_nodes": 0,
            "inferred_nodes": 0,
            "co_occurrence_nodes": 0,
            "morphological_nodes": 0,
            "total_queries": 0,
            "cache_hits": 0,
            "dynamic_additions": 0,
        }
        
        # Load persisted graph if available
        if persistence_path and os.path.exists(persistence_path):
            self._load()
    
    # ══════════════════════════════════════════════════════════════════════
    # STATIC LOADING
    # ══════════════════════════════════════════════════════════════════════
    
    def load_static_taxonomy(self, taxonomy: dict):
        """Load a static CRG taxonomy (the existing MASSIVE_CRG format)."""
        for word, entry in taxonomy.items():
            if word not in self.nodes:
                self.nodes[word] = CRGNode(
                    word=word,
                    is_a=entry.get("is_a", []),
                    related=entry.get("related", []),
                    source="static",
                    confidence=1.0,
                    speculative=False,
                )
            else:
                # Merge: static entries override inferred
                node = self.nodes[word]
                node.is_a = list(set(node.is_a + entry.get("is_a", [])))
                node.related = list(set(node.related + entry.get("related", [])))
                node.source = "static"
                node.confidence = 1.0
                node.speculative = False
            
            # Build adjacency
            self.adjacency[word] = set()
            for cat in self.nodes[word].is_a:
                self.adjacency[word].add(cat)
                self.adjacency[cat].add(word)
            for rel in self.nodes[word].related:
                self.adjacency[word].add(rel)
                self.adjacency[rel].add(word)
        
        self.stats["static_nodes"] = len(taxonomy)
    
    # ══════════════════════════════════════════════════════════════════════
    # DYNAMIC GROWTH
    # ══════════════════════════════════════════════════════════════════════
    
    def encounter(self, word: str, context: str = "",
                  known_neighbors: List[str] = None) -> CRGNode:
        """Called when we encounter an unknown word.
        
        Tries to infer its semantic category from:
        1. Morphological hints (suffix/prefix)
        2. Context co-occurrence with known words
        3. Known neighbors in the generation context
        
        Returns the node (newly created or existing). Marks as SPECULATIVE.
        """
        word = word.lower().strip()
        self.stats["total_queries"] += 1
        
        # Already known?
        if word in self.nodes:
            node = self.nodes[word]
            node.hit_count += 1
            node.last_seen = time.time()
            if context and len(node.context_examples) < 10:
                node.context_examples.append(context[:100])
            self.stats["cache_hits"] += 1
            return node
        
        # ── Infer from morphology ──
        morph_cats = self._infer_morphology(word)
        morph_confidence = 0.3 if morph_cats else 0.0
        
        # ── Infer from context ──
        context_cats, context_related = self._infer_from_context(word, context)
        context_confidence = 0.4 if context_cats else 0.0
        
        # ── Infer from known neighbors ──
        neighbor_cats, neighbor_related = self._infer_from_neighbors(word, known_neighbors or [])
        neighbor_confidence = 0.5 if neighbor_cats else 0.0
        
        # ── Merge inferences ──
        all_cats = list(set(morph_cats + context_cats + neighbor_cats))
        all_related = list(set(context_related + neighbor_related))
        
        # Best confidence from any source
        best_confidence = max(morph_confidence, context_confidence, neighbor_confidence)
        
        # Determine source
        if neighbor_confidence >= context_confidence and neighbor_confidence >= morph_confidence:
            source = "neighbor-inference"
        elif context_confidence >= morph_confidence:
            source = "co-occurrence"
        elif morph_cats:
            source = "morphological"
        else:
            source = "unknown"
            best_confidence = 0.1  # very low confidence
            all_cats = ["unknown"]
        
        # Create speculative node
        node = CRGNode(
            word=word,
            is_a=all_cats[:3],  # limit categories
            related=all_related[:10],  # limit related
            source=source,
            confidence=best_confidence,
            speculative=True,
        )
        node.hit_count = 1
        if context:
            node.context_examples.append(context[:100])
        
        self.nodes[word] = node
        
        # Build adjacency
        self.adjacency[word] = set()
        for cat in all_cats:
            self.adjacency[word].add(cat)
            self.adjacency[cat].add(word)
        for rel in all_related:
            self.adjacency[word].add(rel)
            self.adjacency[rel].add(word)
        
        # Track co-occurrence
        if known_neighbors:
            for neighbor in known_neighbors:
                key = tuple(sorted([word, neighbor]))
                self.co_occurrence[key] += 1
        
        self.stats["dynamic_additions"] += 1
        if source == "morphological":
            self.stats["morphological_nodes"] += 1
        elif source == "co-occurrence":
            self.stats["co_occurrence_nodes"] += 1
        else:
            self.stats["inferred_nodes"] += 1
        
        return node
    
    def confirm(self, word: str):
        """Confirm a speculative node (promote to non-speculative).
        Call this when a word has been seen enough times to be trusted."""
        if word in self.nodes:
            node = self.nodes[word]
            if node.speculative and node.hit_count >= 3:
                node.speculative = False
                node.confidence = min(1.0, node.confidence + 0.2)
    
    def _infer_morphology(self, word: str) -> List[str]:
        """Infer semantic category from word suffix/prefix."""
        cats = []
        for suffix, categories in self.MORPHOLOGY.items():
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                cats.extend(categories)
        return list(set(cats))[:3]
    
    def _infer_from_context(self, word: str, context: str) -> Tuple[List[str], List[str]]:
        """Infer category from the context the word appears in."""
        if not context:
            return [], []
        
        context_lower = context.lower()
        categories = []
        related = []
        
        # Check which category keywords appear in context
        for cat, keywords in self.CATEGORY_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in context_lower)
            if matches >= 2:
                categories.append(cat)
        
        # Extract known words from context as potential related words
        context_words = set(re.findall(r'[a-z]{3,}', context_lower))
        for cw in context_words:
            if cw in self.nodes and cw != word:
                related.append(cw)
        
        return categories[:3], related[:10]
    
    def _infer_from_neighbors(self, word: str, neighbors: List[str]) -> Tuple[List[str], List[str]]:
        """Infer category from known words in the same context window."""
        if not neighbors:
            return [], []
        
        categories = []
        related = []
        
        for neighbor in neighbors:
            if neighbor in self.nodes:
                node = self.nodes[neighbor]
                # Inherit categories from neighbors (weighted by their confidence)
                for cat in node.is_a:
                    if cat not in categories:
                        categories.append(cat)
                related.append(neighbor)
        
        return categories[:3], related[:10]
    
    # ══════════════════════════════════════════════════════════════════════
    # QUERY
    # ══════════════════════════════════════════════════════════════════════
    
    def distance(self, a: str, b: str, max_depth: int = 6) -> int:
        """BFS distance between two words in the CRG.
        is_a edges = 1 hop, related edges = 2 hops.
        Speculative nodes get a penalty (+1 to distance)."""
        if a == b:
            return 0
        
        visited = {a}
        frontier = [(a, 0)]
        
        while frontier:
            next_frontier = []
            for node_word, cost in frontier:
                node = self.nodes.get(node_word)
                if not node:
                    continue
                
                # Check is_a edges (cost 1)
                for neighbor in node.is_a:
                    if neighbor == b:
                        # Penalty for speculative target
                        penalty = 1 if self.nodes.get(b, CRGNode(b)).speculative else 0
                        return cost + 1 + penalty
                    if neighbor not in visited and cost + 1 <= max_depth:
                        visited.add(neighbor)
                        next_frontier.append((neighbor, cost + 1))
                
                # Check related edges (cost 2)
                for neighbor in node.related:
                    if neighbor == b:
                        penalty = 1 if self.nodes.get(b, CRGNode(b)).speculative else 0
                        return cost + 2 + penalty
                    if neighbor not in visited and cost + 2 <= max_depth:
                        visited.add(neighbor)
                        next_frontier.append((neighbor, cost + 2))
            
            frontier = next_frontier
        
        return max_depth + 1
    
    def min_distance_to_zone(self, word: str, zone_words: List[str],
                              max_depth: int = 6) -> int:
        """Minimum CRG distance from any zone word to the target word."""
        if not zone_words:
            return max_depth + 1
        return min(self.distance(z, word, max_depth) for z in zone_words)
    
    def get_node(self, word: str) -> Optional[CRGNode]:
        return self.nodes.get(word.lower().strip())
    
    def is_known(self, word: str) -> bool:
        return word.lower().strip() in self.nodes
    
    def is_speculative(self, word: str) -> bool:
        node = self.nodes.get(word.lower().strip())
        return node.speculative if node else True
    
    def get_categories(self, word: str) -> List[str]:
        node = self.nodes.get(word.lower().strip())
        return node.is_a if node else []
    
    # ══════════════════════════════════════════════════════════════════════
    # SPECULATION ENGINE
    # ══════════════════════════════════════════════════════════════════════
    
    def speculate(self, word: str, context: str = "",
                  zone_words: List[str] = None) -> Dict[str, Any]:
        """Speculate about an unknown word. Returns a speculation report.
        
        This is the 'creative' mode — it tries to figure out what an
        unknown word might mean based on available signals. Clearly flagged.
        """
        word = word.lower().strip()
        
        # Get or create node
        node = self.encounter(word, context, zone_words)
        
        # Compute speculation confidence
        signals = []
        
        # Signal 1: Morphology
        morph = self._infer_morphology(word)
        if morph:
            signals.append(("morphology", 0.3, f"Suffix suggests: {', '.join(morph)}"))
        
        # Signal 2: Context
        if context:
            context_cats, context_rels = self._infer_from_context(word, context)
            if context_cats:
                signals.append(("context", 0.4, f"Context suggests: {', '.join(context_cats)}"))
            if context_rels:
                signals.append(("context-relations", 0.3, f"Near: {', '.join(context_rels[:5])}"))
        
        # Signal 3: Neighbors
        if zone_words:
            neighbor_cats, neighbor_rels = self._infer_from_neighbors(word, zone_words)
            if neighbor_cats:
                signals.append(("neighbors", 0.5, f"Zone neighbors suggest: {', '.join(neighbor_cats)}"))
        
        # Signal 4: Co-occurrence patterns
        co_occurring = []
        for (a, b), count in self.co_occurrence.items():
            if a == word:
                co_occurring.append((b, count))
            elif b == word:
                co_occurring.append((a, count))
        if co_occurring:
            co_occurring.sort(key=lambda x: -x[1])
            signals.append(("co-occurrence", 0.4,
                            f"Frequently paired with: {', '.join(w for w, _ in co_occurring[:3])}"))
        
        # Overall speculation
        best_confidence = max((c for _, c, _ in signals), default=0.1)
        
        return {
            "word": word,
            "speculative": True,
            "confidence": round(best_confidence, 3),
            "signals": signals,
            "inferred_categories": node.is_a,
            "inferred_related": node.related[:5],
            "source": node.source,
            "flag": "⚠️ SPECULATIVE — not in static taxonomy",
        }
    
    # ══════════════════════════════════════════════════════════════════════
    # STATISTICS
    # ══════════════════════════════════════════════════════════════════════
    
    def get_stats(self) -> dict:
        total = len(self.nodes)
        static = sum(1 for n in self.nodes.values() if n.source == "static")
        speculative = sum(1 for n in self.nodes.values() if n.speculative)
        confirmed = total - static - speculative
        
        return {
            "total_nodes": total,
            "static": static,
            "confirmed_dynamic": confirmed,
            "speculative": speculative,
            "total_edges": sum(len(v) for v in self.adjacency.values()),
            "co_occurrence_pairs": len(self.co_occurrence),
            "dynamic_additions": self.stats["dynamic_additions"],
            "cache_hits": self.stats["cache_hits"],
            "total_queries": self.stats["total_queries"],
        }
    
    # ══════════════════════════════════════════════════════════════════════
    # PERSISTENCE
    # ══════════════════════════════════════════════════════════════════════
    
    def save(self, path: Optional[str] = None):
        """Save the CRG to disk."""
        save_path = path or self.persistence_path
        if not save_path:
            return
        
        data = {
            "version": "1.0",
            "nodes": {w: n.to_dict() for w, n in self.nodes.items()},
            "co_occurrence": {f"{a}|{b}": c for (a, b), c in self.co_occurrence.items()},
            "stats": self.stats,
        }
        with open(save_path, "w") as f:
            json.dump(data, f, indent=2)
    
    def _load(self):
        """Load CRG from disk."""
        if not self.persistence_path or not os.path.exists(self.persistence_path):
            return
        try:
            with open(self.persistence_path) as f:
                data = json.load(f)
            
            for word, nd in data.get("nodes", {}).items():
                self.nodes[word] = CRGNode.from_dict(nd)
                # Rebuild adjacency
                node = self.nodes[word]
                self.adjacency[word] = set()
                for cat in node.is_a:
                    self.adjacency[word].add(cat)
                    self.adjacency[cat].add(word)
                for rel in node.related:
                    self.adjacency[word].add(rel)
                    self.adjacency[rel].add(word)
            
            for key, count in data.get("co_occurrence", {}).items():
                a, b = key.split("|")
                self.co_occurrence[tuple(sorted([a, b]))] = count
            
            self.stats.update(data.get("stats", {}))
        except Exception:
            pass  # Start fresh if load fails
    
    # ══════════════════════════════════════════════════════════════════════
    # COMPATIBILITY (drop-in for static dict)
    # ══════════════════════════════════════════════════════════════════════
    
    def get(self, word: str, default: dict = None) -> dict:
        """Dict-like access for compatibility with static CRG format."""
        node = self.nodes.get(word)
        if node:
            return {"is_a": node.is_a, "related": node.related}
        return default or {}
    
    def __contains__(self, word: str) -> bool:
        return word in self.nodes
    
    def __len__(self) -> int:
        return len(self.nodes)
    
    def keys(self):
        return self.nodes.keys()
