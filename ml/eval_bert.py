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
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from transformers import DataCollatorWithPadding
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

# Ajouter le répertoire racine au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml.metrics import compute_metrics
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


def main():
    """Point d'entrée principal."""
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
            
            mlflow.log_metrics(metrics)
            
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
                artifact_path="model",
                registered_model_name="SentimentClassifier_BERT",
                signature=signature,
                pip_requirements=pip_requirements
            )
        
        logger.info("=== Évaluation BERT terminée ===")
        
    except Exception as e:
        logger.error(f"Erreur lors de l'évaluation BERT: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()

