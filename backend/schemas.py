from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# Exact feature order discovered from scaler.pkl (feature_names_in_)
FEATURE_ORDER: list[str] = [
    "Age",
    "Income",
    "Total_Spending",
    "NumWebPurchases",
    "NumStorePurchases",
    "NumWebVisitsMonth",
    "Recency",
]


class CustomerInput(BaseModel):
    """Input features matching the exact schema used to fit scaler.pkl."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Age": 55,
                "Income": 58138,
                "Total_Spending": 1617,
                "NumWebPurchases": 8,
                "NumStorePurchases": 4,
                "NumWebVisitsMonth": 7,
                "Recency": 58,
            }
        },
    )

    Age: int = Field(
        ...,
        ge=1,
        le=150,
        description="Customer age in years (derived as 2025 - Year_Birth in dataset).",
    )
    Income: float = Field(
        ...,
        ge=0,
        le=10_000_000,
        allow_inf_nan=False,
        description="Customer annual household income.",
    )
    Total_Spending: float = Field(
        ...,
        ge=0,
        le=1_000_000,
        allow_inf_nan=False,
        description=(
            "Total amount spent across product categories "
            "(sum of Wines, Fruits, Meat, Fish, Sweet, and Gold products)."
        ),
    )
    NumWebPurchases: int = Field(
        ...,
        ge=0,
        le=1000,
        description="Number of purchases made through the website.",
    )
    NumStorePurchases: int = Field(
        ...,
        ge=0,
        le=1000,
        description="Number of purchases made directly in stores.",
    )
    NumWebVisitsMonth: int = Field(
        ...,
        ge=0,
        le=1000,
        description="Number of visits to the website in the last month.",
    )
    Recency: int = Field(
        ...,
        ge=0,
        le=3650,
        description="Number of days since the customer's last purchase.",
    )

    @field_validator("*", mode="before")
    @classmethod
    def reject_booleans(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not valid numeric inputs.")
        return value


class HealthResponse(BaseModel):
    """Service readiness response."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    scaler_loaded: bool
    n_clusters: int | None = None
    feature_names: list[str]
    message: str


class PredictionResponse(BaseModel):
    """Cluster prediction result returned by POST /api/predict."""

    cluster_id: int = Field(..., ge=0, description="Predicted K-Means cluster identifier.")
    cluster_label: str = Field(..., description="Neutral label for the predicted cluster.")
    inputs: CustomerInput = Field(..., description="Validated input features used for prediction.")
    explanation: str = Field(
        ...,
        description="Plain-language explanation of the K-Means cluster assignment.",
    )
