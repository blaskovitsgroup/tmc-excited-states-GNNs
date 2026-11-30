# Data behind the manuscript figures

[feature_catalog.csv](RSC_DD/descriptor_comparison_20261030/feature_catalog.csv) lists the 2,487 molecular features used by the expanded XGBoost model. Each row gives the feature's position, group, name and source.

[presentation_data.json](RSC_DD/descriptor_comparison_20261030/presentation_data.json) contains model comparison results for excitation energies, absorption bands, charge transfer and spectra. For example, the `energy` entries give the mean absolute error in electronvolts for each model and solvent.

To recalculate the nine-model energy errors from saved predictions and rebuild the plots, follow the [reproduction guide](../REPRODUCIBILITY.md).
