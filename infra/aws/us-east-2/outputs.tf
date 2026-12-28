# SPDX-License-Identifier: Apache-2.0
# Terraform outputs for NKI Magic Box Gate 2 us-east-2 Spot stack.

output "vpc_id" {
  description = "Isolated Gate 2 VPC ID."
  value       = aws_vpc.gate2.id
}

output "s3_vpc_endpoint_id" {
  description = "S3 VPC Gateway Endpoint ID ($0 S3 transfer egress)."
  value       = aws_vpc_endpoint.s3_gateway.id
}

output "neff_cache_bucket" {
  description = "S3 bucket name for compiled .neff cache and weights staging."
  value       = aws_s3_bucket.neff_cache.bucket
}

output "launch_template_id" {
  description = "EC2 Spot one-time Launch Template ID for launch_gate2_spot.sh."
  value       = aws_launch_template.trn2_spot.id
}

output "terminator_scheduler_role_arn" {
  description = "EventBridge Scheduler IAM Role ARN for 4h15m termination safety net."
  value       = aws_iam_role.spot_terminator.arn
}

output "spot_itn_event_rule_arn" {
  description = "EventBridge rule ARN monitoring EC2 Spot Interruption Warnings."
  value       = aws_cloudwatch_event_rule.spot_itn.arn
}
