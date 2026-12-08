from django.contrib.auth.models import AbstractUser
from django.db import models


class User(AbstractUser):
    """Custom user supporting Energy Provider and Energy Consumer roles."""

    ROLE_PROVIDER = 'provider'
    ROLE_CONSUMER = 'consumer'
    ROLE_CHOICES = [
        (ROLE_PROVIDER, 'Energy Provider'),
        (ROLE_CONSUMER, 'Energy Consumer'),
    ]

    role = models.CharField(
        max_length=20,
        choices=ROLE_CHOICES,
        default=ROLE_CONSUMER,
    )
    organization_or_unit = models.CharField(max_length=100, blank=True)

    @property
    def is_provider(self) -> bool:
        return self.role == self.ROLE_PROVIDER

    @property
    def is_consumer(self) -> bool:
        return self.role == self.ROLE_CONSUMER

    def __str__(self) -> str:
        return f"{self.username} ({self.get_role_display()})"
