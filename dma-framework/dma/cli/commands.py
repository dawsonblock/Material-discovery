"""
Command-line interface for DMA framework
"""

import click
from pathlib import Path
import numpy as np
import json
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.panel import Panel
from rich import print as rprint

from ..database.materials_db import MaterialsDB
from ..inverse_design.pipeline import InverseDesignPipeline
from ..models.training import ModelTrainer
from ..config import DMAConfig
from ..simulation.pme_simulator import PMESimulator
from ..inverse_design.validation import AdvancedValidator

console = Console()


@click.group()
@click.option('--config', type=click.Path(exists=True), help='Path to config file')
@click.pass_context
def cli(ctx, config):
    """
    Dynamic Materials Architecture (DMA) Framework
    
    Inverse Design for Quantum Materials
    """
    console.print(Panel.fit(
        "[bold cyan]DMA Framework v1.0[/bold cyan]\n"
        "Inverse Design for Quantum Materials",
        border_style="cyan"
    ))
    
    # Load configuration
    if config:
        ctx.obj = DMAConfig.from_yaml(Path(config))
    else:
        ctx.obj = DMAConfig()


@cli.command()
@click.option('--db-url', default=None, help='Database URL')
@click.pass_obj
def init_database(config, db_url):
    """Initialize materials database"""
    with console.status("[yellow]Initializing database...[/yellow]"):
        db_url = db_url or config.database.url
        db = MaterialsDB(db_url)
        db.create_tables()
    
    console.print("[green]✓ Database initialized successfully[/green]")
    
    # Show stats
    stats = db.get_database_stats()
    
    table = Table(title="Database Statistics", show_header=True, header_style="bold magenta")
    table.add_column("Category", style="cyan", no_wrap=True)
    table.add_column("Count", style="magenta", justify="right")
    
    for key, value in stats.items():
        table.add_row(key.replace('_', ' ').title(), str(value))
    
    console.print(table)


@cli.command()
@click.option('--model-type', type=click.Choice(['regressor', 'vae']), required=True,
              help='Model type to train')
@click.option('--data-path', type=click.Path(exists=True), required=True,
              help='Path to training data (NPZ format)')
@click.option('--save-path', type=click.Path(), required=True,
              help='Path to save trained model')
@click.option('--epochs', type=int, default=None,
              help='Number of training epochs (overrides config)')
@click.option('--validation-split', type=float, default=0.2,
              help='Validation split fraction')
@click.pass_obj
def train(config, model_type, data_path, save_path, epochs, validation_split):
    """Train DMA models"""
    console.print(f"\n[yellow]Training {model_type} model...[/yellow]")
    
    # Load data
    with console.status("[cyan]Loading training data...[/cyan]"):
        data = np.load(data_path)
        console.print(f"[green]✓ Loaded data from {data_path}[/green]")
    
    # Override epochs if specified
    if epochs:
        if model_type == 'regressor':
            config.model.regressor_epochs = epochs
        else:
            config.model.vae_epochs = epochs
    
    # Initialize trainer
    trainer = ModelTrainer(config)
    
    # Train model
    if model_type == 'regressor':
        if 't2_values' not in data or 'spectral_functions' not in data:
            console.print("[red]✗ Missing required data: 't2_values' and 'spectral_functions'[/red]")
            return
        
        t2_values = data['t2_values']
        spectral_functions = data['spectral_functions']
        
        console.print(f"  Dataset size: {len(t2_values)} samples")
        console.print(f"  T₂ range: {t2_values.min()*1e6:.1f} - {t2_values.max()*1e6:.1f} μs")
        
        history = trainer.train_regressor(
            t2_values,
            spectral_functions,
            validation_split=validation_split,
            save_path=Path(save_path),
            plot_progress=False  # CLI doesn't support plots
        )
        
    elif model_type == 'vae':
        if 'spectral_functions' not in data or 'structures' not in data:
            console.print("[red]✗ Missing required data: 'spectral_functions' and 'structures'[/red]")
            return
        
        spectral_functions = data['spectral_functions']
        structures = data['structures']
        
        console.print(f"  Dataset size: {len(spectral_functions)} samples")
        
        history = trainer.train_vae(
            spectral_functions,
            structures,
            validation_split=validation_split,
            save_path=Path(save_path),
            plot_progress=False
        )
    
    console.print(f"\n[green]✓ Training completed![/green]")
    console.print(f"[green]✓ Model saved to {save_path}[/green]")


@cli.command()
@click.option('--target-t2', type=float, required=True,
              help='Target T₂ in microseconds')
@click.option('--num-candidates', type=int, default=50,
              help='Number of candidates to generate')
@click.option('--regressor-path', type=click.Path(exists=True), required=True,
              help='Path to trained regressor model')
@click.option('--vae-path', type=click.Path(exists=True), required=True,
              help='Path to trained VAE model')
@click.option('--save-results', is_flag=True,
              help='Save results to database')
@click.option('--output-file', type=click.Path(),
              help='Save results to JSON file')
@click.pass_obj
def design(config, target_t2, num_candidates, regressor_path, vae_path, 
          save_results, output_file):
    """Run inverse design pipeline"""
    console.print(Panel.fit(
        f"[bold cyan]Starting Inverse Design[/bold cyan]\n"
        f"Target T₂: {target_t2} μs",
        border_style="cyan"
    ))
    
    # Convert μs to seconds
    target_t2_sec = target_t2 * 1e-6
    
    # Initialize database if saving results
    db = MaterialsDB(config.database.url) if save_results else None
    
    # Initialize pipeline
    with console.status("[yellow]Loading models...[/yellow]"):
        pipeline = InverseDesignPipeline(
            regressor_path=Path(regressor_path),
            vae_path=Path(vae_path),
            database=db,
            config=config
        )
    
    # Run design
    candidates = pipeline.design_material(
        target_t2=target_t2_sec,
        num_candidates=num_candidates,
        save_results=save_results
    )
    
    # Display results
    if candidates:
        # Create results table
        table = Table(
            title=f"Top Validated Candidates (Target T₂ = {target_t2} μs)",
            show_header=True,
            header_style="bold magenta"
        )
        
        table.add_column("Rank", style="cyan", justify="center")
        table.add_column("Predicted T₂ (μs)", style="magenta", justify="right")
        table.add_column("Error (%)", style="yellow", justify="right")
        table.add_column("Confidence", style="green", justify="right")
        table.add_column("Status", style="bold", justify="center")
        table.add_column("Disorder", style="red", justify="right")
        table.add_column("Synthesis", justify="right")
        
        # Show top 10 candidates
        for i, candidate in enumerate(candidates[:10], 1):
            error = abs(candidate.predicted_t2 - candidate.target_t2) / candidate.target_t2 * 100
            
            # Color code status
            if candidate.validation_status == "GO":
                status_style = "[green]GO[/green]"
            elif candidate.validation_status == "CAUTION":
                status_style = "[yellow]CAUTION[/yellow]"
            else:
                status_style = "[red]NO-GO[/red]"
            
            table.add_row(
                str(i),
                f"{candidate.predicted_t2*1e6:.2f}",
                f"{error:.1f}",
                f"{candidate.confidence_score:.1%}",
                status_style,
                f"{candidate.disorder_score:.3f}",
                f"{candidate.synthesis_difficulty:.1f}/10"
            )
        
        console.print(table)
        
        # Save to file if requested
        if output_file:
            results_data = {
                'target_t2_us': target_t2,
                'num_candidates': len(candidates),
                'candidates': [c.to_dict() for c in candidates[:10]]
            }
            
            with open(output_file, 'w') as f:
                json.dump(results_data, f, indent=2)
            
            console.print(f"\n[green]✓ Results saved to {output_file}[/green]")
    
    else:
        console.print("[red]✗ No valid candidates found[/red]")


@cli.command()
@click.option('--structure-file', type=click.Path(exists=True), required=True,
              help='Path to structure file (JSON format)')
@click.option('--target-t2', type=float, required=True,
              help='Target T₂ in microseconds')
@click.option('--detailed', is_flag=True,
              help='Show detailed validation report')
@click.pass_obj
def validate(config, structure_file, target_t2, detailed):
    """Validate a specific structure"""
    console.print(f"\n[yellow]Validating structure from {structure_file}...[/yellow]")
    
    # Load structure
    with open(structure_file, 'r') as f:
        structure = json.load(f)
    
    # Initialize simulator
    simulator = PMESimulator(
        temperature=config.simulation.temperature,
        magnetic_field=config.simulation.magnetic_field
    )
    
    # Run validation
    target_t2_sec = target_t2 * 1e-6
    result = simulator.validate_design(
        structure=structure,
        target_t2=target_t2_sec
    )
    
    # Display results
    table = Table(title="Validation Results", show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="magenta")
    
    table.add_row("Target T₂", f"{target_t2} μs")
    table.add_row("Predicted T₂", f"{result.predicted_t2*1e6:.2f} μs")
    table.add_row("Error", f"{abs(result.predicted_t2 - target_t2_sec)/target_t2_sec*100:.1f}%")
    table.add_row("Confidence", f"{result.confidence_score:.1%}")
    
    # Color code status
    if result.validation_status == "GO":
        status = "[green]GO[/green]"
    elif result.validation_status == "CAUTION":
        status = "[yellow]CAUTION[/yellow]"
    else:
        status = "[red]NO-GO[/red]"
    
    table.add_row("Status", status)
    table.add_row("Total Disorder", f"{result.disorder_metrics.total_disorder:.3f}")
    
    if result.failure_reason:
        table.add_row("Failure Reason", f"[red]{result.failure_reason}[/red]")
    
    console.print(table)
    
    # Detailed report if requested
    if detailed:
        # Disorder breakdown
        disorder_table = Table(title="Disorder Analysis", show_header=True)
        disorder_table.add_column("Component", style="cyan")
        disorder_table.add_column("Value", style="magenta")
        
        disorder_table.add_row("Bond Variance", f"{result.disorder_metrics.bond_variance:.3f}")
        disorder_table.add_row("Angle Variance", f"{result.disorder_metrics.angle_variance:.3f}")
        disorder_table.add_row("Site Mixing", f"{result.disorder_metrics.site_mixing:.3f}")
        disorder_table.add_row("Defect Density", f"{result.disorder_metrics.defect_density:.3f}")
        disorder_table.add_row("T₂ Degradation", f"{result.disorder_metrics.predicted_t2_degradation*100:.1f}%")
        
        console.print("\n")
        console.print(disorder_table)


@cli.command()
@click.option('--db-url', default=None, help='Database URL')
@click.pass_obj
def stats(config, db_url):
    """Show database statistics"""
    db_url = db_url or config.database.url
    db = MaterialsDB(db_url)
    
    with console.status("[yellow]Gathering statistics...[/yellow]"):
        stats = db.get_database_stats()
        
        # Get additional statistics
        recent_candidates = db.get_recent_design_candidates(limit=5)
        top_materials = db.get_top_materials_by_t2(limit=5)
    
    # Main statistics
    stats_table = Table(title="DMA Database Statistics", show_header=True, header_style="bold magenta")
    stats_table.add_column("Category", style="cyan", no_wrap=True)
    stats_table.add_column("Count", style="magenta", justify="right")
    
    for key, value in stats.items():
        stats_table.add_row(key.replace('_', ' ').title(), str(value))
    
    console.print(stats_table)
    
    # Recent design candidates
    if recent_candidates:
        console.print("\n")
        recent_table = Table(title="Recent Design Candidates", show_header=True)
        recent_table.add_column("ID", style="cyan")
        recent_table.add_column("Target T₂ (μs)", style="magenta")
        recent_table.add_column("Status", style="bold")
        recent_table.add_column("Confidence", style="green")
        
        for candidate in recent_candidates:
            status_style = {
                "GO": "[green]GO[/green]",
                "CAUTION": "[yellow]CAUTION[/yellow]",
                "NO-GO": "[red]NO-GO[/red]"
            }.get(candidate.validation_status, candidate.validation_status)
            
            recent_table.add_row(
                str(candidate.id),
                f"{candidate.target_t2*1e6:.1f}",
                status_style,
                f"{candidate.confidence_score:.1%}"
            )
        
        console.print(recent_table)
    
    # Top materials by T₂
    if top_materials:
        console.print("\n")
        top_table = Table(title="Top Materials by T₂", show_header=True)
        top_table.add_column("Material", style="cyan")
        top_table.add_column("Formula", style="magenta")
        top_table.add_column("T₂ (μs)", style="green", justify="right")
        
        for mat, t2 in top_materials:
            top_table.add_row(
                mat.name or "Unknown",
                mat.formula,
                f"{t2:.1f}"
            )
        
        console.print(top_table)


@cli.command()
@click.option('--candidate-id', type=int, required=True,
              help='Design candidate ID')
@click.option('--num-perturbations', type=int, default=100,
              help='Number of perturbations for sensitivity analysis')
@click.pass_obj
def analyze(config, candidate_id, num_perturbations):
    """Advanced analysis of design candidate"""
    console.print(f"\n[yellow]Analyzing candidate {candidate_id}...[/yellow]")
    
    # Load from database
    db = MaterialsDB(config.database.url)
    candidate = db.get_design_candidate(candidate_id)
    
    if not candidate:
        console.print(f"[red]✗ Candidate {candidate_id} not found[/red]")
        return
    
    # Initialize validator
    validator = AdvancedValidator(db, temperature=config.simulation.temperature)
    
    # Run comprehensive validation
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Running comprehensive validation...", total=None)
        
        report = validator.comprehensive_validation(
            candidate.structure,
            candidate.target_t2,
            num_perturbations=num_perturbations
        )
        
        progress.update(task, completed=True)
    
    # Display report
    console.print(Panel.fit(
        f"[bold cyan]Validation Report[/bold cyan]\n"
        f"Candidate ID: {candidate_id}",
        border_style="cyan"
    ))
    
    # Summary metrics
    summary_table = Table(show_header=True, header_style="bold magenta")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="magenta")
    
    summary_table.add_row("Pass Rate", f"{report.pass_rate:.1%}")
    summary_table.add_row("Average Confidence", f"{report.avg_confidence:.1%}")
    summary_table.add_row("Synthesis Feasibility", report.synthesis_feasibility)
    
    console.print(summary_table)
    
    # Recommendations
    console.print("\n[bold]Recommendations:[/bold]")
    for i, rec in enumerate(report.recommendations, 1):
        console.print(f"  {i}. {rec}")
    
    # Sensitivity analysis
    if report.sensitivity_analysis:
        sens = report.sensitivity_analysis
        console.print("\n[bold]Sensitivity Analysis:[/bold]")
        console.print(f"  Baseline T₂: {sens['baseline_t2']*1e6:.2f} μs")
        console.print(f"  Mean T₂: {sens['mean_t2']*1e6:.2f} ± {sens['std_t2']*1e6:.2f} μs")
        console.print(f"  CV: {sens['cv_t2']:.1%}")
        console.print(f"  Robust: {'✓' if sens['robust'] else '✗'}")


@cli.command()
def version():
    """Show version information"""
    version_info = {
        'DMA Framework': '1.0.0',
        'Python': '3.9+',
        'PyTorch': '2.0+',
        'License': 'MIT'
    }
    
    table = Table(title="Version Information", show_header=False)
    table.add_column("Component", style="cyan")
    table.add_column("Version", style="magenta")
    
    for component, version in version_info.items():
        table.add_row(component, version)
    
    console.print(table)


if __name__ == '__main__':
    cli()