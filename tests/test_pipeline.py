"""End-to-end pipeline tests."""

import pandas as pd
import pytest

from protein_triage.data.curated import load_curated_dataset
from protein_triage.data.datasets import PropertyDataset, make_splits
from protein_triage.features.biophysical import BiophysicalExtractor


class TestCuratedDataset:
    def test_dataset_has_all_columns(self):
        df = load_curated_dataset(seed=42)
        required = {"sequence_id", "sequence", "is_antimicrobial", "is_hemolytic", "is_cell_penetrating", "source"}
        assert required.issubset(df.columns)

    def test_dataset_not_empty(self):
        df = load_curated_dataset(seed=42)
        assert len(df) > 50

    def test_labels_are_binary(self):
        df = load_curated_dataset(seed=42)
        for col in ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"]:
            assert df[col].isin([0, 1]).all()

    def test_each_source_present(self):
        df = load_curated_dataset(seed=42)
        sources = set(df["source"])
        assert "AMP" in sources
        assert "NEG" in sources
        assert "CPP" in sources

    def test_no_empty_sequences(self):
        df = load_curated_dataset(seed=42)
        assert (df["sequence"].str.len() > 0).all()


class TestSplits:
    def test_make_splits_sizes(self):
        df = load_curated_dataset(seed=42)
        sequences = df["sequence"].tolist()
        biophys = BiophysicalExtractor.extract_batch(sequences)
        # Use random ESM-like features for testing
        import numpy as np
        esm = np.random.randn(len(sequences), 320).astype(np.float32)

        tasks = ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"]
        train_ds, val_ds, test_ds = make_splits(
            df, esm, biophys, tasks, val_size=0.15, test_size=0.15, seed=42
        )

        n = len(df)
        assert len(train_ds) + len(val_ds) + len(test_ds) == n
        assert len(val_ds) >= 1
        assert len(test_ds) >= 1

    def test_dataset_getitem(self):
        import numpy as np
        n, esm_dim, phys_dim, n_tasks = 10, 320, 34, 3
        esm = np.random.randn(n, esm_dim).astype(np.float32)
        phys = np.random.randn(n, phys_dim).astype(np.float32)
        labels = np.random.randint(0, 2, (n, n_tasks)).astype(np.float32)
        ids = [f"seq_{i}" for i in range(n)]

        ds = PropertyDataset(esm, phys, labels, ids)
        item = ds[0]
        assert item["esm_embedding"].shape == (esm_dim,)
        assert item["biophysical"].shape == (phys_dim,)
        assert item["labels"].shape == (n_tasks,)
        assert isinstance(item["seq_id"], str)


class TestModelForward:
    def test_fusion_model_forward(self):
        import torch
        from protein_triage.models.fusion import MultiTaskFusionModel

        model = MultiTaskFusionModel(esm_dim=320, biophysical_dim=34, n_tasks=3)
        esm = torch.randn(4, 320)
        phys = torch.randn(4, 34)
        out = model(esm, phys)
        assert out.shape == (4, 3)

    def test_esm_only_forward(self):
        import torch
        from protein_triage.models.fusion import SingleModalMLP

        model = SingleModalMLP(input_dim=320, n_tasks=3)
        x = torch.randn(4, 320)
        out = model(x)
        assert out.shape == (4, 3)

    def test_biophysical_only_forward(self):
        import torch
        from protein_triage.models.fusion import BiophysicalMLP

        model = BiophysicalMLP(input_dim=34, n_tasks=3)
        x = torch.randn(4, 34)
        out = model(x)
        assert out.shape == (4, 3)

    def test_fusion_predict(self):
        import torch
        from protein_triage.models.fusion import MultiTaskFusionModel

        model = MultiTaskFusionModel(esm_dim=320, biophysical_dim=34, n_tasks=3)
        esm = torch.randn(4, 320)
        phys = torch.randn(4, 34)
        probs = model.predict(esm, phys)
        assert probs.shape == (4, 3)
        assert (probs >= 0).all() and (probs <= 1).all()


class TestGNN:
    def test_residue_graph_builder(self):
        import torch
        from protein_triage.models.gnn import ResidueGraphBuilder

        builder = ResidueGraphBuilder(k=5)
        emb = torch.randn(50, 320)
        edge_index, _ = builder.build(emb)
        assert edge_index.shape[0] == 2  # COO format
        assert edge_index.shape[1] > 0  # some edges

    def test_lightweight_gnn(self):
        import torch
        from protein_triage.models.gnn import LightweightGNN

        gnn = LightweightGNN(in_dim=320, hidden_dims=[128, 64], dropout=0.0, k=5)
        emb = torch.randn(50, 320)
        out = gnn(emb)
        assert out.shape == (64,)


class TestRankCandidates:
    def test_rank_output_format(self, tmp_path):
        import torch
        from protein_triage.models.fusion import MultiTaskFusionModel

        # Create a dummy model checkpoint (matches default smoke config: ESM-2 8M, dim=320)
        model = MultiTaskFusionModel(esm_dim=320, biophysical_dim=34, n_tasks=3)
        ckpt_path = tmp_path / "model.pt"
        torch.save(
            {
                "model_state": model.state_dict(),
                "epoch": 0,
                "val_metrics": {},
                "esm_dim": 320,
                "phys_dim": 34,
                "n_tasks": 3,
                "task_columns": ["is_antimicrobial", "is_hemolytic", "is_cell_penetrating"],
            },
            ckpt_path,
        )

        # Create candidate CSV
        candidates_csv = tmp_path / "candidates.csv"
        pd.DataFrame(
            {
                "sequence_id": ["a", "b"],
                "sequence": ["ACDEFGHIKLMNPQRSTVWY", "LLLLVVVVIIIIMMMMFFFFYYYY"],
            }
        ).to_csv(candidates_csv, index=False)

        from protein_triage.evaluate import rank_candidates

        output = tmp_path / "ranked.csv"
        ranked = rank_candidates(
            str(candidates_csv), str(ckpt_path), str(output),
        )
        assert output.exists()
        assert "therapeutic_score" in ranked.columns
        assert "risk_flags" in ranked.columns
        # Risky sequence (all hydrophobic) should have risk flags
        risky_row = ranked[ranked["sequence_id"] == "b"].iloc[0]
        safe_row = ranked[ranked["sequence_id"] == "a"].iloc[0]
        assert risky_row["risk_flags"] != "none"
        assert safe_row["adjusted_score"] >= risky_row["adjusted_score"]
