"""
Pronunciation metrics and scoring system
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import json


class PronunciationMetrics:
    """Calculate and aggregate pronunciation assessment metrics"""

    def __init__(self):
        """Initialize pronunciation metrics calculator"""
        self.weights = {
            'exact_match_rate': 0.4,
            'similarity_score': 0.3,
            'phoneme_error_rate': 0.3
        }

        # Error type weights for detailed analysis
        self.error_weights = {
            'substitutions': 1.0,
            'deletions': 1.2,
            'insertions': 0.8,
            'voicing_errors': 0.6,
            'manner_errors': 1.0,
            'place_errors': 1.0
        }

    def calculate_overall_score(self, accuracy_metrics: Dict) -> float:
        """
        Calculate overall pronunciation score (0-100)

        Args:
            accuracy_metrics: Dictionary with accuracy metrics

        Returns:
            Overall pronunciation score between 0 and 100
        """
        exact_match = accuracy_metrics.get('exact_match_rate', 0.0)
        similarity = accuracy_metrics.get('similarity_score', 0.0)
        per = accuracy_metrics.get('phoneme_error_rate', 1.0)

        # Convert PER to accuracy (lower PER is better)
        per_accuracy = max(0.0, 1.0 - per)

        # Weighted combination
        overall_score = (
            self.weights['exact_match_rate'] * exact_match +
            self.weights['similarity_score'] * similarity +
            self.weights['phoneme_error_rate'] * per_accuracy
        )

        return min(100.0, max(0.0, overall_score * 100))

    def calculate_error_severity_score(self, error_patterns: Dict) -> Dict[str, float]:
        """
        Calculate severity scores for different error types

        Args:
            error_patterns: Dictionary with error pattern lists

        Returns:
            Dictionary with severity scores for each error type
        """
        severity_scores = {}

        total_errors = sum(len(errors) for errors in error_patterns.values())
        if total_errors == 0:
            return {error_type: 0.0 for error_type in self.error_weights.keys()}

        for error_type, weight in self.error_weights.items():
            error_count = len(error_patterns.get(error_type, []))
            severity_scores[error_type] = (error_count * weight) / total_errors

        return severity_scores

    def calculate_phoneme_category_accuracy(self, expected_phonemes: List[str],
                                          actual_phonemes: List[str],
                                          alignment: List[Tuple[Optional[str], Optional[str]]]) -> Dict[str, Dict]:
        """
        Calculate accuracy for different phoneme categories (vowels, consonants, etc.)

        Returns:
            Dictionary with accuracy metrics for each phoneme category
        """
        # Define phoneme categories
        categories = {
            'vowels': ['AA', 'AE', 'AH', 'AO', 'AW', 'AY', 'EH', 'ER', 'EY', 'IH', 'IY', 'OW', 'OY', 'UH', 'UW'],
            'stops': ['B', 'D', 'G', 'P', 'T', 'K'],
            'fricatives': ['DH', 'F', 'S', 'SH', 'TH', 'V', 'Z', 'ZH', 'HH'],
            'nasals': ['M', 'N', 'NG'],
            'liquids': ['L', 'R'],
            'semivowels': ['W', 'Y']
        }

        category_stats = {}

        for category, phonemes in categories.items():
            correct = 0
            total = 0

            for exp_phoneme, act_phoneme in alignment:
                if exp_phoneme in phonemes:
                    total += 1
                    if exp_phoneme == act_phoneme:
                        correct += 1

            accuracy = correct / total if total > 0 else 0.0
            category_stats[category] = {
                'accuracy': accuracy,
                'correct': correct,
                'total': total
            }

        return category_stats

    def generate_pronunciation_report(self, assessment_results: Dict) -> Dict:
        """
        Generate comprehensive pronunciation assessment report

        Args:
            assessment_results: Results from PhonemeComparator.calculate_detailed_scores()

        Returns:
            Comprehensive report dictionary
        """
        accuracy_metrics = assessment_results.get('accuracy_metrics', {})
        error_patterns = assessment_results.get('error_patterns', {})
        timing_metrics = assessment_results.get('timing_metrics', {})

        # Calculate overall score
        overall_score = self.calculate_overall_score(accuracy_metrics)

        # Calculate error severity
        error_severity = self.calculate_error_severity_score(error_patterns)

        # Determine performance level
        performance_level = self._get_performance_level(overall_score)

        return {
            'overall_score': overall_score,
            'performance_level': performance_level,
            'accuracy_breakdown': {
                'exact_match_rate': accuracy_metrics.get('exact_match_rate', 0.0) * 100,
                'similarity_score': accuracy_metrics.get('similarity_score', 0.0) * 100,
                'phoneme_error_rate': accuracy_metrics.get('phoneme_error_rate', 1.0) * 100
            },
            'error_analysis': {
                'total_errors': sum(len(errors) for errors in error_patterns.values()),
                'error_breakdown': {k: len(v) for k, v in error_patterns.items()},
                'error_severity': error_severity
            },
            'detailed_errors': error_patterns,
            'timing_analysis': timing_metrics,
            'phoneme_stats': {
                'expected_count': len(assessment_results.get('expected_phonemes', [])),
                'actual_count': len(assessment_results.get('actual_phonemes', []))
            }
        }

    def _get_performance_level(self, score: float) -> str:
        """Determine performance level based on overall score"""
        if score >= 90:
            return "Excellent"
        elif score >= 80:
            return "Good"
        elif score >= 70:
            return "Fair"
        elif score >= 60:
            return "Poor"
        else:
            return "Very Poor"

    def _generate_recommendations(self, error_patterns: Dict, accuracy_metrics: Dict) -> List[str]:
        """Generate pronunciation improvement recommendations"""
        recommendations = []

        # Check for common error patterns
        substitutions = error_patterns.get('substitutions', [])
        deletions = error_patterns.get('deletions', [])
        insertions = error_patterns.get('insertions', [])
        voicing_errors = error_patterns.get('voicing_errors', [])

        if len(substitutions) > 0:
            recommendations.append(f"Focus on phoneme accuracy - {len(substitutions)} substitution errors detected")

        if len(deletions) > 2:
            recommendations.append("Practice complete pronunciation - some phonemes are being dropped")

        if len(insertions) > 2:
            recommendations.append("Work on precise articulation - extra phonemes being added")

        if len(voicing_errors) > 0:
            recommendations.append("Pay attention to voiced/voiceless distinctions")

        # Check overall accuracy
        exact_match = accuracy_metrics.get('exact_match_rate', 0.0)
        if exact_match < 0.7:
            recommendations.append("Overall phoneme accuracy needs improvement")

        per = accuracy_metrics.get('phoneme_error_rate', 1.0)
        if per > 0.3:
            recommendations.append("High error rate - consider slowing down speech for clarity")

        if not recommendations:
            recommendations.append("Good pronunciation overall - minor refinements possible")

        return recommendations

    def calculate_batch_metrics(self, batch_results: List[Dict]) -> Dict:
        """
        Calculate aggregate metrics for a batch of pronunciation assessments

        Args:
            batch_results: List of assessment results from multiple audio files

        Returns:
            Aggregated metrics and statistics
        """
        if not batch_results:
            return {}

        # Aggregate scores
        overall_scores = []
        accuracy_metrics = []
        error_counts = {error_type: 0 for error_type in self.error_weights.keys()}

        for result in batch_results:
            # Get overall score
            if 'overall_score' in result:
                overall_scores.append(result['overall_score'])
            else:
                # Calculate if not present
                acc_metrics = result.get('accuracy_metrics', {})
                score = self.calculate_overall_score(acc_metrics)
                overall_scores.append(score)

            # Aggregate accuracy metrics
            acc_metrics = result.get('accuracy_metrics', {})
            accuracy_metrics.append(acc_metrics)

            # Count errors
            error_patterns = result.get('error_patterns', {})
            for error_type in error_counts.keys():
                error_counts[error_type] += len(error_patterns.get(error_type, []))

        # Calculate aggregate statistics
        return {
            'batch_size': len(batch_results),
            'overall_statistics': {
                'mean_score': np.mean(overall_scores),
                'std_score': np.std(overall_scores),
                'min_score': np.min(overall_scores),
                'max_score': np.max(overall_scores),
                'median_score': np.median(overall_scores)
            },
            'accuracy_statistics': {
                'mean_exact_match': np.mean([m.get('exact_match_rate', 0) for m in accuracy_metrics]),
                'mean_similarity': np.mean([m.get('similarity_score', 0) for m in accuracy_metrics]),
                'mean_per': np.mean([m.get('phoneme_error_rate', 1) for m in accuracy_metrics])
            },
            'error_statistics': error_counts,
            'performance_distribution': {
                level: sum(1 for score in overall_scores if self._get_performance_level(score) == level)
                for level in ["Excellent", "Good", "Fair", "Poor", "Very Poor"]
            }
        }

    def export_results_to_json(self, results: Dict, output_path: str):
        """Export results to JSON file"""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Results exported to {output_path}")
        except Exception as e:
            print(f"Error exporting results: {e}")

    def create_summary_report(self, batch_metrics: Dict) -> str:
        """Create a human-readable summary report"""
        if not batch_metrics:
            return "No data available for report generation."

        report = []
        report.append("=== PRONUNCIATION ASSESSMENT SUMMARY ===\n")

        # Overall statistics
        stats = batch_metrics.get('overall_statistics', {})
        report.append(f"Batch Size: {batch_metrics.get('batch_size', 0)} files")
        report.append(f"Mean Score: {stats.get('mean_score', 0):.1f}/100")
        report.append(f"Score Range: {stats.get('min_score', 0):.1f} - {stats.get('max_score', 0):.1f}")
        report.append(f"Standard Deviation: {stats.get('std_score', 0):.1f}\n")

        # Performance distribution
        perf_dist = batch_metrics.get('performance_distribution', {})
        report.append("Performance Distribution:")
        for level, count in perf_dist.items():
            percentage = (count / batch_metrics.get('batch_size', 1)) * 100
            report.append(f"  {level}: {count} files ({percentage:.1f}%)")

        report.append("")

        # Accuracy breakdown
        acc_stats = batch_metrics.get('accuracy_statistics', {})
        report.append("Accuracy Metrics:")
        report.append(f"  Exact Match Rate: {acc_stats.get('mean_exact_match', 0)*100:.1f}%")
        report.append(f"  Similarity Score: {acc_stats.get('mean_similarity', 0)*100:.1f}%")
        report.append(f"  Phoneme Error Rate: {acc_stats.get('mean_per', 0)*100:.1f}%")

        report.append("")

        # Error analysis
        error_stats = batch_metrics.get('error_statistics', {})
        total_errors = sum(error_stats.values())
        report.append(f"Total Errors: {total_errors}")
        if total_errors > 0:
            report.append("Error Breakdown:")
            for error_type, count in error_stats.items():
                percentage = (count / total_errors) * 100
                report.append(f"  {error_type}: {count} ({percentage:.1f}%)")

        return "\n".join(report)


if __name__ == "__main__":
    # Test the metrics calculator
    metrics = PronunciationMetrics()

    # Sample data
    sample_accuracy = {
        'exact_match_rate': 0.85,
        'similarity_score': 0.90,
        'phoneme_error_rate': 0.15
    }

    sample_errors = {
        'substitutions': [('EH', 'AH')],
        'deletions': [],
        'insertions': ['UH'],
        'voicing_errors': [],
        'manner_errors': [],
        'place_errors': []
    }

    # Calculate overall score
    score = metrics.calculate_overall_score(sample_accuracy)
    print(f"Overall Score: {score:.1f}/100")

    # Generate report
    sample_results = {
        'accuracy_metrics': sample_accuracy,
        'error_patterns': sample_errors,
        'timing_metrics': {},
        'expected_phonemes': ['HH', 'EH', 'L', 'OW'],
        'actual_phonemes': ['HH', 'AH', 'L', 'OW', 'UH']
    }

    report = metrics.generate_pronunciation_report(sample_results)
    print("\nSample Report:")
    print(json.dumps(report, indent=2))