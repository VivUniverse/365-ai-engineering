from pydantic import BaseModel, Field, field_validator, ValidationError


class PipelineJob(BaseModel):
    job_name: str = Field(min_length=3, max_length=40)
    priority: int = Field(ge=1, le=10, default=5)
    timeout_seconds: int = Field(ge=30, le=3600, default=300)
    callback_url: str

    @field_validator("job_name")
    @classmethod
    def strip_and_check_first_digit(cls, value):
        value = value.strip()
        if value[0].isdigit():
            raise ValueError("Job name must not start with a number")
        return value.lower()
    
    @field_validator("callback_url")
    @classmethod
    def url_not_used(cls, value):
        if not value.startswith("https://"):
            raise ValueError("Callback URL mude use HTTPS")
        return value
    

job1 = PipelineJob(job_name=" Anthropic", callback_url="https://VivUniverse.com")
print(job1.model_dump())

try:
    job2 = PipelineJob(job_name="01Google", callback_url="https://VivUniverse.com")

except ValidationError as err:
    print(err)

try:
    job3 = PipelineJob(job_name="OpenAI", callback_url="VivUniverse.com")

except ValidationError as err:
    print(err)