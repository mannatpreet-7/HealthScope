"""HealthScope - healthcare analytics & diabetes risk prediction.

A small, well organised package that powers the Streamlit application:

- ``config``        dataset schema, labels, units and shared copy
- ``theme``         colour palette and Plotly styling helpers
- ``data_loader``   loads (or reproduces) the diabetes dataset
- ``preprocessing`` domain cleaning and leak-free sklearn pipelines
- ``eda``           exploratory analysis figures
- ``modeling``      model training, cross-validation and evaluation
- ``insights``      derived statistics and written insights
"""

__version__ = "1.0.0"
