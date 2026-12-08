from django.contrib import admin
from django.contrib.auth.admin import UserAdmin as BaseUserAdmin
from .models import User


@admin.register(User)
class UserAdmin(BaseUserAdmin):
    list_display = ('username', 'email', 'role', 'organization_or_unit', 'is_staff')
    list_filter = ('role', 'is_staff', 'is_active')
    fieldsets = BaseUserAdmin.fieldsets + (
        ('VoltGuard Role', {'fields': ('role', 'organization_or_unit')}),
    )
    add_fieldsets = BaseUserAdmin.add_fieldsets + (
        ('VoltGuard Role', {'fields': ('role', 'organization_or_unit')}),
    )
