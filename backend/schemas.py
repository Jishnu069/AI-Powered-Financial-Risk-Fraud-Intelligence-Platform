# ============================================================
# AI-Powered Financial Risk & Fraud Intelligence Platform
# Pydantic Request Schemas
# ============================================================

from pydantic import BaseModel, Field


# ============================================================
# Transaction Prediction Request
# ============================================================

class TransactionRequest(BaseModel):

    # --------------------------------------------------------
    # Transaction Features
    # --------------------------------------------------------

    Amount: float = Field(
        ...,
        description="Transaction amount"
    )

    Value: float = Field(
        ...,
        description="Transaction value"
    )


    # --------------------------------------------------------
    # Categorical Features
    # --------------------------------------------------------

    ProviderId: str = Field(
        ...,
        description="Transaction provider ID"
    )

    ProductId: str = Field(
        ...,
        description="Product ID"
    )

    ProductCategory: str = Field(
        ...,
        description="Product category"
    )

    ChannelId: str = Field(
        ...,
        description="Transaction channel ID"
    )


    # --------------------------------------------------------
    # Transaction Strategy
    # --------------------------------------------------------

    PricingStrategy: int = Field(
        ...,
        description="Pricing strategy used for the transaction"
    )


    # --------------------------------------------------------
    # Time Features
    # --------------------------------------------------------

    hour: int = Field(
        ...,
        ge=0,
        le=23,
        description="Transaction hour (0-23)"
    )

    day_of_week: int = Field(
        ...,
        ge=0,
        le=6,
        description="Day of week (0=Monday, 6=Sunday)"
    )

    month: int = Field(
        ...,
        ge=1,
        le=12,
        description="Transaction month (1-12)"
    )

    is_weekend: int = Field(
        0,
        ge=0,
        le=1,
        description="Whether the transaction occurred on a weekend"
    )


    # --------------------------------------------------------
    # Historical Transaction Features
    # --------------------------------------------------------

    time_since_previous_transaction: float = Field(
        0.0,
        ge=0,
        description="Time elapsed since the previous transaction"
    )

    previous_amount: float = Field(
        0.0,
        description="Amount of the previous transaction"
    )

    previous_transaction_count: int = Field(
        0,
        ge=0,
        description="Number of previous transactions"
    )

    previous_amount_average: float = Field(
        0.0,
        ge=0,
        description="Average amount of previous transactions"
    )

    user_previous_transaction_count: int = Field(
        0,
        ge=0,
        description="Number of previous transactions by the user"
    )


    # --------------------------------------------------------
    # Transaction Amount Change Features
    # --------------------------------------------------------

    amount_change_from_previous: float = Field(
        0.0,
        description="Difference between current and previous amount"
    )

    amount_change_ratio: float = Field(
        0.0,
        description="Ratio of current amount to previous amount"
    )