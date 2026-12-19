from datetime import date as Date, datetime

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt


class ModelTokenUsage(BaseModel):
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt
    total_tokens: NonNegativeInt
    llm_calls: NonNegativeInt


class DailyTokenUsage(ModelTokenUsage):
    date: Date = Field(description="UTC date of the usage totals.")
    request_count: NonNegativeInt
    by_model: dict[str, ModelTokenUsage] = Field(
        description="Usage by provider:model key, with dots and dollar signs replaced by underscores."
    )
    updated_at: datetime | None = Field(description="Last update in UTC, or null before the first recorded usage.")


class UserTokenUsageResponse(BaseModel):
    user_id: str
    daily_limit: PositiveInt | None = Field(description="Daily token quota, or null when unlimited.")
    remaining_tokens: NonNegativeInt | None = Field(description="Tokens remaining today, or null when unlimited.")
    today: DailyTokenUsage
    history: list[DailyTokenUsage] = Field(description="Recorded days, newest first, including today if available.")
