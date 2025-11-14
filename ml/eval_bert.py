"""
Script d'évaluation pour BERT (DistilBERT).
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import logging
import torch
import tempfile
import time
import matplotlib
matplotlib.use('Agg')  # Backend non-interactif pour éviter les problèmes
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, roc_curve, auc, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from transformers import DataCollatorWithPadding
from datasets import Dataset

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.metrics import compute_metrics, get_confusion_matrix
from mlflow_config import start_run
import mlflow
import mlflow.pytorch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_data():
    """Charge les données."""
    data_dir = Path(__file__).parent.parent / "data" / "processed"
    
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    
    # Limiter la taille pour l'évaluation rapide (BERT est lent)
    train_df = train_df.sample(n=min(10000, len(train_df)), random_state=42)
    val_df = val_df.sample(n=min(2000, len(val_df)), random_state=42)
    
    return train_df, val_df, test_df


def preprocess_data(tokenizer, texts, max_length=128):
    """Prétraite les textes pour BERT."""
    return tokenizer(
        texts.tolist(),
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt"
    )


def tokenize_function(examples, tokenizer, max_length=128):
    """Fonction de tokenization pour datasets."""
    return tokenizer(
        examples['text_processed'],
        truncation=True,
        padding='max_length',
        max_length=max_length
    )


def compute_metrics_bert(eval_pred):
    """Calcule les métriques pour BERT."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def plot_confusion_matrix(y_true, y_pred, output_path: str):
    """Génère et sauvegarde une matrice de confusion."""
    cm = get_confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title('Matrice de confusion')
    plt.ylabel('Vraie classe')
    plt.xlabel('Classe prédite')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Matrice de confusion sauvegardée: {output_path}")


def plot_roc_curve(y_true, y_proba, output_path: str):
    """Génère et sauvegarde une courbe ROC."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de faux positifs')
    plt.ylabel('Taux de vrais positifs')
    plt.title('Courbe ROC')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Courbe ROC sauvegardée: {output_path}")


def save_classification_report(y_true, y_pred, output_path: str):
    """Sauvegarde le rapport de classification dans un fichier texte."""
    report = classification_report(y_true, y_pred, 
                                   target_names=['Negative', 'Positive'])
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("Rapport de classification\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
    
    logger.info(f"Rapport de classification sauvegardé: {output_path}")


def main():
    """Point d'entrée principal."""
    start_time = time.time()  # Mesurer le temps de début
    
    try:
        logger.info("=== Évaluation de BERT ===")
        
        # Charger les données
        train_df, val_df, test_df = load_data()
        
        # Charger le modèle et tokenizer
        model_name = "distilbert-base-uncased"  # Plus léger que BERT
        logger.info(f"Chargement du modèle: {model_name}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=2
        )
        
        # Préparer les datasets
        train_dataset = Dataset.from_pandas(train_df[['text_processed', 'sentiment']])
        val_dataset = Dataset.from_pandas(val_df[['text_processed', 'sentiment']])
        
        train_dataset = train_dataset.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=['text_processed']
        )
        train_dataset = train_dataset.rename_column('sentiment', 'labels')
        
        val_dataset = val_dataset.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=['text_processed']
        )
        val_dataset = val_dataset.rename_column('sentiment', 'labels')
        
        # Arguments d'entraînement
        # Utiliser des chemins absolus pour éviter les problèmes sur Windows
        base_dir = Path(__file__).parent.parent
        output_dir = base_dir / "bert_output"
        
        # Utiliser directement un répertoire temporaire pour les logs TensorBoard
        # pour éviter les problèmes de chemin Windows avec espaces et caractères spéciaux
        logging_dir = Path(tempfile.mkdtemp(prefix="bert_logs_"))
        logger.info(f"Utilisation du répertoire temporaire pour les logs TensorBoard: {logging_dir}")
        
        # Créer le répertoire de sortie
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Désactiver pin_memory si aucun GPU n'est disponible pour éviter l'avertissement
        use_pin_memory = torch.cuda.is_available()
        
        training_args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=3,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            warmup_steps=500,
            weight_decay=0.01,
            logging_dir=str(logging_dir),
            logging_steps=100,
            eval_strategy="epoch",  # Renommé depuis evaluation_strategy dans transformers récent
            save_strategy="epoch",
            load_best_model_at_end=True,
            dataloader_pin_memory=use_pin_memory,  # Désactiver si pas de GPU
        )
        
        # Data collator
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        
        # Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            compute_metrics=compute_metrics_bert,
        )
        
        # Entraîner
        logger.info("Entraînement en cours...")
        trainer.train()
        
        # Évaluer
        logger.info("Évaluation en cours...")
        eval_results = trainer.evaluate()
        
        logger.info("Métriques de validation:")
        for key, value in eval_results.items():
            if 'eval_' in key:
                logger.info(f"  {key}: {value:.4f}")
        
        # Prédictions sur le test set
        test_dataset = Dataset.from_pandas(test_df[['text_processed', 'sentiment']])
        test_dataset = test_dataset.map(
            lambda x: tokenize_function(x, tokenizer),
            batched=True,
            remove_columns=['text_processed']
        )
        test_dataset = test_dataset.rename_column('sentiment', 'labels')
        
        predictions = trainer.predict(test_dataset)
        y_test_pred = np.argmax(predictions.predictions, axis=1)
        y_test_proba = torch.softmax(torch.tensor(predictions.predictions), dim=1)[:, 1].numpy()
        y_test = test_df['sentiment'].values
        
        # Métriques complètes
        metrics = compute_metrics(y_test, y_test_pred, y_test_proba)
        
        logger.info("Métriques sur le test set:")
        for key, value in metrics.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # Logger dans MLflow
        with start_run(run_name="bert_model_distilbert"):
            mlflow.log_params({
                'model_name': model_name,
                'max_length': 128,
                'num_epochs': 3,
                'batch_size': 16,
            })
            
            # Calculer et logger la durée d'exécution
            elapsed_time = time.time() - start_time
            mlflow.log_metric("training_duration_seconds", elapsed_time)
            mlflow.log_metric("training_duration_minutes", elapsed_time / 60)
            logger.info(f"Durée totale d'exécution: {elapsed_time:.2f} secondes ({elapsed_time/60:.2f} minutes)")
            
            mlflow.log_metrics(metrics)
            
            # Créer un répertoire temporaire pour les artifacts
            with tempfile.TemporaryDirectory() as temp_dir:
                temp_path = Path(temp_dir)
                
                # Générer et sauvegarder la matrice de confusion
                cm_path = temp_path / "confusion_matrix.png"
                plot_confusion_matrix(y_test, y_test_pred, str(cm_path))
                mlflow.log_artifact(str(cm_path), "plots")
                
                # Générer et sauvegarder la courbe ROC
                if y_test_proba is not None:
                    roc_path = temp_path / "roc_curve.png"
                    plot_roc_curve(y_test, y_test_proba, str(roc_path))
                    mlflow.log_artifact(str(roc_path), "plots")
                
                # Sauvegarder le rapport de classification
                report_path = temp_path / "classification_report.txt"
                save_classification_report(y_test, y_test_pred, str(report_path))
                mlflow.log_artifact(str(report_path), "reports")
            
            # Créer une signature manuelle pour éviter les problèmes de device
            # (au lieu d'utiliser input_example qui cause des conflits CPU/CUDA)
            from mlflow.models import ModelSignature
            from mlflow.types import Schema, TensorSpec
            
            input_schema = Schema([
                TensorSpec(np.dtype('int64'), [-1, 128], "input_ids")
            ])
            output_schema = Schema([
                TensorSpec(np.dtype('float32'), [-1, 2], "logits")
            ])
            signature = ModelSignature(inputs=input_schema, outputs=output_schema)
            
            # Préparer les requirements pip pour éviter les avertissements sur les versions locales
            # Obtenir les versions sans les labels locaux (+cu130, etc.)
            torch_version = torch.__version__.split('+')[0] if '+' in torch.__version__ else torch.__version__
            
            try:
                import torchvision
                torchvision_version = torchvision.__version__.split('+')[0] if '+' in torchvision.__version__ else torchvision.__version__
            except ImportError:
                torchvision_version = None
            
            pip_requirements = [
                f"torch=={torch_version}",
                "transformers",
                "datasets",
                "scikit-learn",
                "numpy",
                "pandas"
            ]
            
            if torchvision_version:
                pip_requirements.insert(1, f"torchvision=={torchvision_version}")
            
            # Log du modèle avec signature manuelle et requirements explicites
            mlflow.pytorch.log_model(
                model,
                name="model",
                registered_model_name="SentimentClassifier_BERT",
                signature=signature,
                pip_requirements=pip_requirements
            )
            
            logger.info("Modèle et artifacts loggés dans MLflow")
        
        logger.info("=== Évaluation BERT terminée ===")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'évaluation BERT: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

