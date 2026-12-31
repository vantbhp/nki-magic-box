# SPDX-License-Identifier: Apache-2.0
# Production-clean AWS us-east-2 Spot Terraform stack for NKI Magic Box Gate 2.
# Security guarantees: Zero SSH port 22, SSM Session Manager only, IMDSv2 required,
# S3 VPC Gateway Endpoint ($0 egress), $50 budget alerts (50/80/100%), 4h00m kill-switch.

terraform {
  required_version = ">= 1.7.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.70"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "aws" {
  region = var.aws_region
  default_tags {
    tags = {
      Project     = var.project_name
      Environment = var.environment
      ManagedBy   = "terraform"
      License     = "Apache-2.0"
    }
  }
}

data "aws_caller_identity" "current" {}

data "aws_ssm_parameter" "ubuntu_2404_ami" {
  name = "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id"
}

resource "random_id" "bucket_suffix" {
  byte_length = 4
}

# ---------------------------------------------------------------------------
# 1. VPC + Subnets + S3 VPC Gateway Endpoint ($0 S3 transfer egress)
# ---------------------------------------------------------------------------
resource "aws_vpc" "gate2" {
  cidr_block           = var.vpc_cidr
  enable_dns_hostnames = true
  enable_dns_support   = true
  tags                 = { Name = "${var.project_name}-${var.environment}-vpc" }
}

resource "aws_internet_gateway" "gate2" {
  vpc_id = aws_vpc.gate2.id
  tags   = { Name = "${var.project_name}-${var.environment}-igw" }
}

resource "aws_subnet" "az_a" {
  vpc_id                  = aws_vpc.gate2.id
  cidr_block              = var.subnet_cidr_a
  availability_zone       = "${var.aws_region}a"
  map_public_ip_on_launch = true
  tags                    = { Name = "${var.project_name}-${var.environment}-az-a" }
}

resource "aws_subnet" "az_b" {
  vpc_id                  = aws_vpc.gate2.id
  cidr_block              = var.subnet_cidr_b
  availability_zone       = "${var.aws_region}b"
  map_public_ip_on_launch = true
  tags                    = { Name = "${var.project_name}-${var.environment}-az-b" }
}

resource "aws_route_table" "gate2" {
  vpc_id = aws_vpc.gate2.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.gate2.id
  }
  tags = { Name = "${var.project_name}-${var.environment}-rt" }
}

resource "aws_route_table_association" "az_a" {
  subnet_id      = aws_subnet.az_a.id
  route_table_id = aws_route_table.gate2.id
}

resource "aws_route_table_association" "az_b" {
  subnet_id      = aws_subnet.az_b.id
  route_table_id = aws_route_table.gate2.id
}

resource "aws_vpc_endpoint" "s3_gateway" {
  vpc_id            = aws_vpc.gate2.id
  service_name      = "com.amazonaws.${var.aws_region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.gate2.id]
  tags              = { Name = "${var.project_name}-${var.environment}-s3-gw-ep" }
}

# ---------------------------------------------------------------------------
# 2. S3 .neff Cache & Weights Staging Bucket (1d abort MPU, 7d/30d lifecycle)
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "neff_cache" {
  bucket        = "${var.project_name}-neff-cache-${var.aws_region}-${random_id.bucket_suffix.hex}"
  force_destroy = false
}

resource "aws_s3_bucket_public_access_block" "neff_cache" {
  bucket                  = aws_s3_bucket.neff_cache.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "neff_cache" {
  bucket = aws_s3_bucket.neff_cache.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "neff_cache" {
  bucket = aws_s3_bucket.neff_cache.id

  rule {
    id     = "abort-incomplete-multipart-1d"
    status = "Enabled"
    filter {}
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }

  rule {
    id     = "expire-scratch-neff-7d"
    status = "Enabled"
    filter {
      prefix = "neff/scratch/"
    }
    expiration {
      days = 7
    }
  }

  rule {
    id     = "expire-release-neff-30d"
    status = "Enabled"
    filter {
      prefix = "neff/releases/"
    }
    expiration {
      days = 30
    }
  }
}

# ---------------------------------------------------------------------------
# 3. Least-Privilege IAM Instance Profile (SSM Only, Scoped S3, No Keys)
# ---------------------------------------------------------------------------
data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "trn2_node" {
  name               = "${var.project_name}-${var.environment}-node-role"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy_attachment" "ssm_core" {
  role       = aws_iam_role.trn2_node.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

data "aws_iam_policy_document" "trn2_least_priv" {
  statement {
    sid = "ScopedNeffCacheBucket"
    actions = [
      "s3:GetObject",
      "s3:PutObject",
      "s3:AbortMultipartUpload",
      "s3:ListBucket",
    ]
    resources = [
      aws_s3_bucket.neff_cache.arn,
      "${aws_s3_bucket.neff_cache.arn}/*",
    ]
  }

  statement {
    sid       = "LiveSpotPriceReadOnly"
    actions   = ["ec2:DescribeSpotPriceHistory"]
    resources = ["*"]
  }

  statement {
    sid       = "CloudWatchTelemetryMetrics"
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["NKIMagicBox"]
    }
  }
}

resource "aws_iam_role_policy" "trn2_least_priv" {
  name   = "${var.project_name}-${var.environment}-least-priv"
  role   = aws_iam_role.trn2_node.id
  policy = data.aws_iam_policy_document.trn2_least_priv.json
}

resource "aws_iam_instance_profile" "trn2_node" {
  name = "${var.project_name}-${var.environment}-profile"
  role = aws_iam_role.trn2_node.name
}

# Dedicated EventBridge Scheduler IAM role for 4h15m hard EC2 terminate kill-switch
data "aws_iam_policy_document" "scheduler_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["scheduler.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "spot_terminator" {
  name               = "${var.project_name}-${var.environment}-terminator"
  assume_role_policy = data.aws_iam_policy_document.scheduler_assume.json
}

data "aws_iam_policy_document" "spot_terminator_policy" {
  statement {
    sid       = "TerminateGate2TaggedSpotOnly"
    actions   = ["ec2:TerminateInstances"]
    resources = ["arn:aws:ec2:${var.aws_region}:${data.aws_caller_identity.current.account_id}:instance/*"]
    condition {
      test     = "StringEquals"
      variable = "aws:ResourceTag/Project"
      values   = [var.project_name]
    }
  }
}

resource "aws_iam_role_policy" "spot_terminator" {
  name   = "${var.project_name}-${var.environment}-terminate-only"
  role   = aws_iam_role.spot_terminator.id
  policy = data.aws_iam_policy_document.spot_terminator_policy.json
}

# ---------------------------------------------------------------------------
# 4. Security Group (ZERO Inbound SSH Port 22 — SSM Session Manager Only)
# ---------------------------------------------------------------------------
resource "aws_security_group" "trn2_node" {
  name        = "${var.project_name}-${var.environment}-sg"
  description = "Zero-SSH security group for NKI Magic Box trn2.48xlarge Spot node (SSM only)."
  vpc_id      = aws_vpc.gate2.id

  # Strictly ZERO inbound port 22 SSH rules. All operator access uses AWS SSM Session Manager.
  egress {
    description = "Outbound HTTPS for SSM, S3 VPC Endpoint, HuggingFace, and Neuron apt/pip mirrors"
    from_port   = 443
    to_port     = 443
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound HTTP for Ubuntu apt archive mirrors"
    from_port   = 80
    to_port     = 80
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  egress {
    description = "Outbound UDP DNS to VPC Resolver and AWS Link-Local DNS"
    from_port   = 53
    to_port     = 53
    protocol    = "udp"
    cidr_blocks = [var.vpc_cidr, "169.254.169.253/32"]
  }

  egress {
    description = "Outbound TCP DNS to VPC Resolver and AWS Link-Local DNS"
    from_port   = 53
    to_port     = 53
    protocol    = "tcp"
    cidr_blocks = [var.vpc_cidr, "169.254.169.253/32"]
  }

  egress {
    description = "Outbound UDP NTP for Amazon Time Sync Service and clock discipline"
    from_port   = 123
    to_port     = 123
    protocol    = "udp"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ---------------------------------------------------------------------------
# 5. EC2 Spot One-Time Launch Template (IMDSv2 Required, 100 GiB gp3 Root)
# ---------------------------------------------------------------------------
locals {
  user_data_cloud_init = <<-EOF
    #cloud-config
    write_files:
      - path: /etc/systemd/system/nki-spot-watcher.service
        permissions: "0644"
        content: |
          ${indent(6, file("${path.module}/nki-spot-watcher.service"))}
      - path: /etc/systemd/system/nki-max-runtime.service
        permissions: "0644"
        content: |
          ${indent(6, file("${path.module}/nki-max-runtime.service"))}
      - path: /etc/systemd/system/nki-max-runtime.timer
        permissions: "0644"
        content: |
          ${indent(6, file("${path.module}/nki-max-runtime.timer"))}
    runcmd:
      - systemctl daemon-reload
      - systemctl enable --now nki-max-runtime.timer
      - systemctl enable --now nki-spot-watcher.service
  EOF
}

resource "aws_launch_template" "trn2_spot" {
  name_prefix   = "${var.project_name}-trn2-spot-"
  image_id      = data.aws_ssm_parameter.ubuntu_2404_ami.value
  instance_type = var.instance_type

  iam_instance_profile {
    arn = aws_iam_instance_profile.trn2_node.arn
  }

  vpc_security_group_ids = [aws_security_group.trn2_node.id]

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 1
    instance_metadata_tags      = "enabled"
  }

  block_device_mappings {
    device_name = "/dev/sda1"
    ebs {
      volume_type           = "gp3"
      volume_size           = var.root_volume_gib
      encrypted             = true
      delete_on_termination = true
    }
  }

  instance_market_options {
    market_type = "spot"
    spot_options {
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
      max_price                      = var.spot_max_price_usd
    }
  }

  user_data = base64encode(local.user_data_cloud_init)

  tag_specifications {
    resource_type = "instance"
    tags = {
      Name        = "${var.project_name}-${var.environment}"
      Project     = var.project_name
      Environment = var.environment
    }
  }
}

# ---------------------------------------------------------------------------
# 6. AWS Budgets $50 Hard Alerts (50% / 80% / 100%)
# ---------------------------------------------------------------------------
resource "aws_budgets_budget" "gate2_cap" {
  name         = "${var.project_name}-${var.environment}-monthly-50usd"
  budget_type  = "COST"
  limit_amount = var.monthly_budget_limit_usd
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  dynamic "notification" {
    for_each = toset(["50", "80", "100"])
    content {
      comparison_operator        = "GREATER_THAN"
      threshold                  = tonumber(notification.value)
      threshold_type             = "PERCENTAGE"
      notification_type          = "ACTUAL"
      subscriber_email_addresses = var.budget_alert_emails
    }
  }
}

# ---------------------------------------------------------------------------
# 7. EventBridge Spot Interruption Warning (ITN) Rule + CloudWatch Log Target
# ---------------------------------------------------------------------------
resource "aws_cloudwatch_log_group" "spot_itn" {
  name              = "/aws/events/${var.project_name}-${var.environment}-spot-itn"
  retention_in_days = 14
}

data "aws_iam_policy_document" "spot_itn_logs_policy" {
  statement {
    sid = "AllowEventBridgeSpotITNLogDelivery"
    actions = [
      "logs:CreateLogStream",
      "logs:PutLogEvents",
    ]
    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
    resources = ["${aws_cloudwatch_log_group.spot_itn.arn}:*"]
  }
}

resource "aws_cloudwatch_log_resource_policy" "spot_itn_events" {
  policy_name     = "${var.project_name}-${var.environment}-spot-itn-events"
  policy_document = data.aws_iam_policy_document.spot_itn_logs_policy.json
}

resource "aws_cloudwatch_event_rule" "spot_itn" {
  name        = "${var.project_name}-${var.environment}-spot-itn"
  description = "Captures EC2 Spot Instance Interruption Warnings and Rebalance Recommendations."
  event_pattern = jsonencode({
    source = ["aws.ec2"]
    detail-type = [
      "EC2 Spot Instance Interruption Warning",
      "EC2 Instance Rebalance Recommendation",
    ]
  })
}

resource "aws_cloudwatch_event_target" "spot_itn_logs" {
  rule       = aws_cloudwatch_event_rule.spot_itn.name
  target_id  = "SpotITNCloudWatchLogs"
  arn        = aws_cloudwatch_log_group.spot_itn.arn
  depends_on = [aws_cloudwatch_log_resource_policy.spot_itn_events]
}
