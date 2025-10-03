import json
import csv
from typing import Dict, List, Optional
from dataclasses import asdict
import os
from datetime import datetime

from squim_evaluator import AudioQualityMetrics


class QualityReporter:
    """
    Generate reports for audio quality evaluation results.
    """
    
    @staticmethod
    def print_metrics(metrics: AudioQualityMetrics, filename: str = ""):
        """
        Print metrics in a formatted way.
        
        Args:
            metrics: AudioQualityMetrics object
            filename: Optional filename to display
        """
        header = f"Audio Quality Metrics{' for ' + filename if filename else ''}"
        print("=" * len(header))
        print(header)
        print("=" * len(header))
        print(f"STOI (Short-Time Objective Intelligibility): {metrics.stoi:.4f}")
        print(f"PESQ (Wideband Perceptual Evaluation):       {metrics.pesq:.4f}")
        print(f"SI-SDR (Scale-Invariant SDR):                {metrics.si_sdr:.4f}")
        if metrics.mos is not None:
            print(f"MOS (Mean Opinion Score):                    {metrics.mos:.4f}")
        print()
    
    @staticmethod
    def print_summary(results: Dict[str, AudioQualityMetrics]):
        """
        Print summary statistics for multiple files.
        
        Args:
            results: Dictionary mapping filenames to metrics
        """
        if not results:
            print("No results to display")
            return
        
        # Calculate averages (excluding NaN values)
        stoi_values = [m.stoi for m in results.values() if not str(m.stoi) == 'nan']
        pesq_values = [m.pesq for m in results.values() if not str(m.pesq) == 'nan']
        si_sdr_values = [m.si_sdr for m in results.values() if not str(m.si_sdr) == 'nan']
        mos_values = [m.mos for m in results.values() if m.mos is not None and not str(m.mos) == 'nan']
        
        print("Summary Statistics")
        print("=" * 50)
        print(f"Total files evaluated: {len(results)}")
        print(f"Successful evaluations: {len(stoi_values)}")
        print()
        
        if stoi_values:
            print("Average Metrics:")
            print(f"  STOI:   {sum(stoi_values) / len(stoi_values):.4f}")
            print(f"  PESQ:   {sum(pesq_values) / len(pesq_values):.4f}")
            print(f"  SI-SDR: {sum(si_sdr_values) / len(si_sdr_values):.4f}")
            if mos_values:
                print(f"  MOS:    {sum(mos_values) / len(mos_values):.4f}")
        print()
    
    @staticmethod
    def save_to_json(
        results: Dict[str, AudioQualityMetrics], 
        output_path: str,
        include_metadata: bool = True
    ):
        """
        Save results to JSON file.
        
        Args:
            results: Dictionary mapping filenames to metrics
            output_path: Path to save JSON file
            include_metadata: Whether to include metadata
        """
        output_data = {}
        
        if include_metadata:
            output_data['metadata'] = {
                'evaluation_time': datetime.now().isoformat(),
                'total_files': len(results),
                'model_info': {
                    'objective_model': 'SQUIM_OBJECTIVE',
                    'subjective_model': 'SQUIM_SUBJECTIVE'
                }
            }
        
        output_data['results'] = {
            filename: metrics.to_dict() 
            for filename, metrics in results.items()
        }
        
        # Calculate summary statistics
        stoi_values = [m.stoi for m in results.values() if not str(m.stoi) == 'nan']
        pesq_values = [m.pesq for m in results.values() if not str(m.pesq) == 'nan']
        si_sdr_values = [m.si_sdr for m in results.values() if not str(m.si_sdr) == 'nan']
        mos_values = [m.mos for m in results.values() if m.mos is not None and not str(m.mos) == 'nan']
        
        if stoi_values:
            output_data['summary'] = {
                'avg_stoi': sum(stoi_values) / len(stoi_values),
                'avg_pesq': sum(pesq_values) / len(pesq_values),
                'avg_si_sdr': sum(si_sdr_values) / len(si_sdr_values),
                'successful_evaluations': len(stoi_values),
                'total_files': len(results)
            }
            if mos_values:
                output_data['summary']['avg_mos'] = sum(mos_values) / len(mos_values)
        
        with open(output_path, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Results saved to: {output_path}")
    
    @staticmethod
    def save_to_csv(results: Dict[str, AudioQualityMetrics], output_path: str):
        """
        Save results to CSV file.
        
        Args:
            results: Dictionary mapping filenames to metrics
            output_path: Path to save CSV file
        """
        fieldnames = ['filename', 'stoi', 'pesq', 'si_sdr']
        
        # Check if any result has MOS
        has_mos = any(m.mos is not None for m in results.values())
        if has_mos:
            fieldnames.append('mos')
        
        with open(output_path, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            for filename, metrics in results.items():
                row = {
                    'filename': filename,
                    'stoi': metrics.stoi,
                    'pesq': metrics.pesq,
                    'si_sdr': metrics.si_sdr
                }
                if has_mos:
                    row['mos'] = metrics.mos
                
                writer.writerow(row)
        
        print(f"Results saved to: {output_path}")
    
    @staticmethod
    def generate_report(
        results: Dict[str, AudioQualityMetrics],
        output_dir: str,
        report_name: str = "audio_quality_report"
    ):
        """
        Generate comprehensive report with multiple formats.
        
        Args:
            results: Dictionary mapping filenames to metrics
            output_dir: Directory to save reports
            report_name: Base name for report files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate JSON report
        json_path = os.path.join(output_dir, f"{report_name}.json")
        QualityReporter.save_to_json(results, json_path)
        
        # Generate CSV report
        csv_path = os.path.join(output_dir, f"{report_name}.csv")
        QualityReporter.save_to_csv(results, csv_path)
        
        # Generate text summary
        txt_path = os.path.join(output_dir, f"{report_name}_summary.txt")
        with open(txt_path, 'w') as f:
            f.write("Audio Quality Evaluation Report\n")
            f.write("=" * 40 + "\n\n")
            
            # Calculate statistics
            stoi_values = [m.stoi for m in results.values() if not str(m.stoi) == 'nan']
            pesq_values = [m.pesq for m in results.values() if not str(m.pesq) == 'nan']
            si_sdr_values = [m.si_sdr for m in results.values() if not str(m.si_sdr) == 'nan']
            mos_values = [m.mos for m in results.values() if m.mos is not None and not str(m.mos) == 'nan']
            
            f.write(f"Total files evaluated: {len(results)}\n")
            f.write(f"Successful evaluations: {len(stoi_values)}\n\n")
            
            if stoi_values:
                f.write("Average Metrics:\n")
                f.write(f"  STOI:   {sum(stoi_values) / len(stoi_values):.4f}\n")
                f.write(f"  PESQ:   {sum(pesq_values) / len(pesq_values):.4f}\n")
                f.write(f"  SI-SDR: {sum(si_sdr_values) / len(si_sdr_values):.4f}\n")
                if mos_values:
                    f.write(f"  MOS:    {sum(mos_values) / len(mos_values):.4f}\n")
                f.write("\n")
            
            f.write("Individual Results:\n")
            f.write("-" * 20 + "\n")
            for filename, metrics in results.items():
                f.write(f"{filename}:\n")
                f.write(f"  STOI: {metrics.stoi:.4f}, PESQ: {metrics.pesq:.4f}, SI-SDR: {metrics.si_sdr:.4f}")
                if metrics.mos is not None:
                    f.write(f", MOS: {metrics.mos:.4f}")
                f.write("\n\n")
        
        print(f"Text summary saved to: {txt_path}")
        print(f"Complete report generated in: {output_dir}")