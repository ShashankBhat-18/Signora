"""
Evaluation metrics for translation performance.
Includes BLEU, METEOR, Levenshtein distance, and latency metrics.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
from dataclasses import dataclass
from src.utils import logger
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import time


@dataclass
class EvaluationMetrics:
    """Container for evaluation results."""
    bleu_score: float
    meteor_score: float
    levenshtein_distance: float
    latency_mean: float
    latency_std: float
    latency_p95: float
    accuracy: float
    total_samples: int


class TranslationEvaluator:
    """Evaluate sign language translation performance."""
    
    def __init__(self):
        self.results = []
    
    def compute_bleu(self, predicted: str, reference: str, n_gram: int = 4) -> float:
        """
        Compute BLEU score (simplified implementation).
        Returns score between 0 and 1.
        """
        pred_tokens = predicted.lower().split()
        ref_tokens = reference.lower().split()
        
        if len(pred_tokens) == 0:
            return 0.0
        
        # Compute n-gram precision
        precision_scores = []
        
        for n in range(1, n_gram + 1):
            # Get n-grams
            pred_ngrams = [tuple(pred_tokens[i:i+n]) for i in range(len(pred_tokens)-n+1)]
            ref_ngrams = [tuple(ref_tokens[i:i+n]) for i in range(len(ref_tokens)-n+1)]
            
            if len(pred_ngrams) == 0:
                precision_scores.append(0.0)
                continue
            
            # Count matches
            matches = 0
            for pred_ngram in set(pred_ngrams):
                matches += min(pred_ngrams.count(pred_ngram), ref_ngrams.count(pred_ngram))
            
            precision = matches / len(pred_ngrams)
            precision_scores.append(precision)
        
        # Geometric mean of precisions
        if all(p > 0 for p in precision_scores):
            bleu = (np.prod(precision_scores)) ** (1.0 / len(precision_scores))
        else:
            bleu = 0.0
        
        # Apply brevity penalty
        if len(pred_tokens) < len(ref_tokens):
            brevity_penalty = np.exp(1 - len(ref_tokens) / len(pred_tokens))
            bleu *= brevity_penalty
        
        return bleu
    
    def compute_meteor(self, predicted: str, reference: str) -> float:
        """
        Compute METEOR score (simplified implementation).
        Returns score between 0 and 1.
        """
        pred_tokens = set(predicted.lower().split())
        ref_tokens = set(reference.lower().split())
        
        if len(pred_tokens) == 0 and len(ref_tokens) == 0:
            return 1.0
        if len(pred_tokens) == 0 or len(ref_tokens) == 0:
            return 0.0
        
        # Compute precision and recall
        matches = len(pred_tokens & ref_tokens)
        precision = matches / len(pred_tokens) if len(pred_tokens) > 0 else 0.0
        recall = matches / len(ref_tokens) if len(ref_tokens) > 0 else 0.0
        
        if precision + recall == 0:
            return 0.0
        
        # F-score
        f_score = (10 * precision * recall) / (9 * precision + recall)
        
        return f_score
    
    def compute_levenshtein_distance(self, predicted: str, reference: str) -> float:
        """
        Compute Levenshtein (edit) distance normalized by reference length.
        Returns normalized distance between 0 and 1.
        """
        pred_tokens = predicted.lower().split()
        ref_tokens = reference.lower().split()
        
        # Dynamic programming for Levenshtein distance
        m, n = len(pred_tokens), len(ref_tokens)
        
        # Create distance matrix
        dp = np.zeros((m + 1, n + 1))
        
        # Initialize
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j
        
        # Fill matrix
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if pred_tokens[i-1] == ref_tokens[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = 1 + min(
                        dp[i-1][j],      # deletion
                        dp[i][j-1],      # insertion
                        dp[i-1][j-1]     # substitution
                    )
        
        distance = dp[m][n]
        
        # Normalize by reference length
        if n > 0:
            normalized = distance / n
        else:
            normalized = 1.0 if m > 0 else 0.0
        
        return normalized
    
    def compute_accuracy(self, predicted: str, reference: str, threshold: float = 0.8) -> float:
        """
        Compute accuracy based on BLEU threshold.
        Returns 1.0 if BLEU >= threshold, else 0.0
        """
        bleu = self.compute_bleu(predicted, reference)
        return 1.0 if bleu >= threshold else 0.0
    
    def evaluate_batch(self, predicted: List[str], references: List[str],
                      latencies: Optional[List[float]] = None) -> EvaluationMetrics:
        """
        Evaluate batch of translations.
        
        Args:
            predicted: List of predicted glosses
            references: List of reference glosses
            latencies: Optional list of latency measurements
        
        Returns:
            EvaluationMetrics object
        """
        if len(predicted) != len(references):
            logger.error("Predicted and references must have same length")
            return EvaluationMetrics(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0)
        
        n = len(predicted)
        
        # Compute metrics for each sample
        bleu_scores = []
        meteor_scores = []
        levenshtein_scores = []
        accuracy_scores = []
        
        for pred, ref in zip(predicted, references):
            bleu_scores.append(self.compute_bleu(pred, ref))
            meteor_scores.append(self.compute_meteor(pred, ref))
            levenshtein_scores.append(self.compute_levenshtein_distance(pred, ref))
            accuracy_scores.append(self.compute_accuracy(pred, ref))
        
        # Compute statistics
        mean_bleu = np.mean(bleu_scores)
        mean_meteor = np.mean(meteor_scores)
        mean_levenshtein = np.mean(levenshtein_scores)
        accuracy = np.mean(accuracy_scores)
        
        # Latency statistics
        if latencies and len(latencies) > 0:
            mean_latency = np.mean(latencies)
            std_latency = np.std(latencies)
            p95_latency = np.percentile(latencies, 95)
        else:
            mean_latency = 0.0
            std_latency = 0.0
            p95_latency = 0.0
        
        metrics = EvaluationMetrics(
            bleu_score=mean_bleu,
            meteor_score=mean_meteor,
            levenshtein_distance=mean_levenshtein,
            latency_mean=mean_latency,
            latency_std=std_latency,
            latency_p95=p95_latency,
            accuracy=accuracy,
            total_samples=n
        )
        
        # Log results
        logger.info(f"BLEU: {mean_bleu:.3f}")
        logger.info(f"METEOR: {mean_meteor:.3f}")
        logger.info(f"Levenshtein: {mean_levenshtein:.3f}")
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"Mean Latency: {mean_latency:.3f}s")
        
        return metrics
    
    def generate_report(self, metrics: EvaluationMetrics, output_dir: Path):
        """
        Generate evaluation report with plots.
        
        Args:
            metrics: EvaluationMetrics object
            output_dir: Directory to save report
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create summary report
        report_text = f"""
# Signora Translation Evaluation Report

## Summary
- Total Samples: {metrics.total_samples}
- Accuracy: {metrics.accuracy:.2%}
- Mean Latency: {metrics.latency_mean:.3f}s
- P95 Latency: {metrics.latency_p95:.3f}s

## Translation Quality Metrics
- BLEU Score: {metrics.bleu_score:.3f}
- METEOR Score: {metrics.meteor_score:.3f}
- Levenshtein Distance: {metrics.levenshtein_distance:.3f}

## Latency Performance
- Mean: {metrics.latency_mean:.3f}s
- Std Dev: {metrics.latency_std:.3f}s
- 95th Percentile: {metrics.latency_p95:.3f}s

## Latency Target
- Target: < 2.0s
- Meeting Target: {'✅ YES' if metrics.latency_p95 < 2.0 else '❌ NO'}
"""
        
        report_path = output_dir / "evaluation_report.md"
        with open(report_path, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Report saved to {report_path}")


def main():
    """Test the evaluator."""
    evaluator = TranslationEvaluator()
    
    # Test cases
    predicted = [
        "HOW YOU FEELING TODAY",
        "TAKE TWO TABLET TWICE DAY",
        "WHERE HURT"
    ]
    
    references = [
        "HOW YOU FEEL TODAY",
        "TAKE TWO TABLET TWICE DAY",
        "WHERE PAIN"
    ]
    
    latencies = [0.5, 0.8, 0.3]
    
    metrics = evaluator.evaluate_batch(predicted, references, latencies)
    
    print(f"\nEvaluation Results:")
    print(f"BLEU: {metrics.bleu_score:.3f}")
    print(f"METEOR: {metrics.meteor_score:.3f}")
    print(f"Accuracy: {metrics.accuracy:.3f}")


if __name__ == "__main__":
    main()

