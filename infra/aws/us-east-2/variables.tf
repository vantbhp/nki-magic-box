# SPDX-License-Identifier: Apache-2.0
# Input variables for NKI Magic Box Gate 2 AWS us-east-2 Spot infrastructure.

variable "aws_region" {
  description = "AWS region for Trainium2 Spot deployment (pinned to us-east-2 for lowest Spot rates)."
  type        = string
  default     = "us-east-2"
}

variable "project_name" {
  description = "Resource name prefix."
  type        = string
  default     = "nki-magic-box"
}

variable "environment" {
  description = "Environment label."
  type        = string
  default     = "gate2-spot"
}

variable "vpc_cidr" {
  description = "CIDR block for isolated Gate 2 VPC."
  type        = string
  default     = "10.42.0.0/16"
}

variable "subnet_cidr_a" {
  description = "Subnet CIDR in us-east-2a."
  type        = string
  default     = "10.42.1.0/24"
}

variable "subnet_cidr_b" {
  description = "Subnet CIDR in us-east-2b."
  type        = string
  default     = "10.42.2.0/24"
}

variable "instance_type" {
  description = "AWS Trainium2 target instance type."
  type        = string
  default     = "trn2.48xlarge"
}

variable "spot_max_price_usd" {
  description = "Hard maximum hourly Spot bid cap in USD (spike guard)."
  type        = string
  default     = "11.50"
}

variable "root_volume_gib" {
  description = "Root gp3 EBS volume size in GiB."
  type        = number
  default     = 100
}

variable "monthly_budget_limit_usd" {
  description = "Hard monthly AWS Budgets alert limit in USD."
  type        = string
  default     = "50"
}

variable "budget_alert_emails" {
  description = "Email addresses notified at 50%, 80%, and 100% of the $50 monthly budget."
  type        = list(string)
  default     = ["ops-alerts@example.invalid"]
}

variable "gateway_control_plane_url" {
  description = "Optional HTTPS control plane endpoint notified by Spot ITN watcher."
  type        = string
  default     = "http://127.0.0.1:8000"
}
