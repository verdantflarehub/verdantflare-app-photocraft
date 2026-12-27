from .models import PhotoCraftError


def reject_limits(args, prefix=""):
    for key in ("budget_limit", "budget_per_call", "total_budget", "budget_unit", "price_ceiling",
                "budget", "points", "platform_points", "quote_id", "approved", "approval", "approval_id", "budget_approved"):
        if isinstance(args, dict) and key in args:
            raise PhotoCraftError("unsupported_parameter", "Update the client and query image.budget separately.",
                                  400, {"field": prefix + key})
