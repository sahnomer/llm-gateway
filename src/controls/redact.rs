//! Prompt hooks, including regex-based PII redaction applied *before* a
//! prompt leaves the gateway.

use std::collections::BTreeMap;

use regex::Regex;

use crate::canonical::ChatRequest;
use crate::config::RedactionConfig;

/// A transformation applied to every request before routing.
pub trait PromptHook: Send + Sync {
    fn name(&self) -> &str;
    /// Mutate the request in place; returns counts per rule for metrics.
    fn apply(&self, req: &mut ChatRequest) -> BTreeMap<String, u32>;
}

pub const BUILTIN_RULES: &[&str] = &[
    "email",
    "credit_card",
    "us_ssn",
    "aws_access_key",
    "ipv4",
    "phone",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Validator {
    None,
    Luhn,
}

#[derive(Debug)]
struct Rule {
    name: String,
    regex: Regex,
    replacement: String,
    validator: Validator,
}

#[derive(Debug)]
pub struct Redactor {
    rules: Vec<Rule>,
}

fn builtin(name: &str) -> Option<(&'static str, &'static str, Validator)> {
    Some(match name {
        "email" => (
            r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            "[REDACTED_EMAIL]",
            Validator::None,
        ),
        // 13-19 digits with optional separators; Luhn-checked to avoid order ids etc.
        "credit_card" => (
            r"\b(?:\d[ -]?){12,18}\d\b",
            "[REDACTED_CARD]",
            Validator::Luhn,
        ),
        "us_ssn" => (r"\b\d{3}-\d{2}-\d{4}\b", "[REDACTED_SSN]", Validator::None),
        "aws_access_key" => (
            r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
            "[REDACTED_AWS_KEY]",
            Validator::None,
        ),
        "ipv4" => (
            r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b",
            "[REDACTED_IP]",
            Validator::None,
        ),
        "phone" => (
            r"\+?\d{1,3}[ .-]?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b",
            "[REDACTED_PHONE]",
            Validator::None,
        ),
        _ => return None,
    })
}

fn luhn_valid(candidate: &str) -> bool {
    let digits: Vec<u32> = candidate.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| {
            if i % 2 == 1 {
                let dd = d * 2;
                if dd > 9 { dd - 9 } else { dd }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

impl Redactor {
    pub fn from_config(cfg: &RedactionConfig) -> anyhow::Result<Self> {
        let mut rules = Vec::new();
        // Built-ins in canonical order so e.g. card numbers win over phone numbers.
        for &name in BUILTIN_RULES {
            if !cfg.builtin.iter().any(|b| b == name) {
                continue;
            }
            let (pattern, replacement, validator) = builtin(name).expect("listed builtin exists");
            rules.push(Rule {
                name: name.to_owned(),
                regex: Regex::new(pattern)?,
                replacement: replacement.to_owned(),
                validator,
            });
        }
        for c in &cfg.custom {
            rules.push(Rule {
                name: c.name.clone(),
                regex: Regex::new(&c.pattern)?,
                replacement: c.replacement.clone(),
                validator: Validator::None,
            });
        }
        Ok(Self { rules })
    }

    /// Redact one string; returns the new text and counts per rule.
    pub fn redact(&self, input: &str, counts: &mut BTreeMap<String, u32>) -> Option<String> {
        let mut text: Option<String> = None;
        for rule in &self.rules {
            let current = text.as_deref().unwrap_or(input);
            let mut hits = 0u32;
            let replaced = rule
                .regex
                .replace_all(current, |caps: &regex::Captures<'_>| {
                    let m = &caps[0];
                    if rule.validator == Validator::Luhn && !luhn_valid(m) {
                        m.to_owned()
                    } else {
                        hits += 1;
                        rule.replacement.clone()
                    }
                });
            if hits > 0 {
                *counts.entry(rule.name.clone()).or_default() += hits;
                text = Some(replaced.into_owned());
            }
        }
        text
    }
}

impl PromptHook for Redactor {
    fn name(&self) -> &str {
        "pii_redaction"
    }

    fn apply(&self, req: &mut ChatRequest) -> BTreeMap<String, u32> {
        let mut counts = BTreeMap::new();
        for m in &mut req.messages {
            if let Some(content) = m.content.as_deref()
                && let Some(new) = self.redact(content, &mut counts)
            {
                m.content = Some(new);
            }
            for call in &mut m.tool_calls {
                if let Some(new) = self.redact(&call.arguments, &mut counts) {
                    call.arguments = new;
                }
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::Message;
    use crate::config::CustomRedactionRule;

    fn redactor() -> Redactor {
        Redactor::from_config(&RedactionConfig {
            enabled: true,
            builtin: BUILTIN_RULES.iter().map(|s| (*s).to_owned()).collect(),
            custom: vec![CustomRedactionRule {
                name: "employee_id".into(),
                pattern: r"\bEMP-\d{6}\b".into(),
                replacement: "[REDACTED_EMPLOYEE]".into(),
            }],
        })
        .unwrap()
    }

    #[test]
    fn redacts_builtin_and_custom_patterns() {
        let r = redactor();
        let mut req = ChatRequest::new(
            "m",
            vec![Message::user(
                "Mail jane.doe@example.com, card 4111 1111 1111 1111, ssn 123-45-6789, \
                 key AKIAIOSFODNN7EXAMPLE, host 10.0.12.7, call +1 415-555-0100, id EMP-123456",
            )],
        );
        let counts = r.apply(&mut req);
        let out = req.messages[0].text();
        for secret in [
            "jane.doe",
            "4111",
            "123-45-6789",
            "AKIAIOSFODNN7EXAMPLE",
            "10.0.12.7",
            "555-0100",
            "EMP-123456",
        ] {
            assert!(!out.contains(secret), "{secret} leaked in: {out}");
        }
        assert_eq!(counts["email"], 1);
        assert_eq!(counts["credit_card"], 1);
        assert_eq!(counts["employee_id"], 1);
    }

    #[test]
    fn luhn_avoids_false_positive_on_order_numbers() {
        let r = redactor();
        let mut counts = BTreeMap::new();
        assert!(
            r.redact("order 1234567890123 shipped", &mut counts)
                .is_none()
        );
        assert!(counts.is_empty());
    }

    #[test]
    fn untouched_text_is_not_reallocated() {
        let r = redactor();
        let mut counts = BTreeMap::new();
        assert_eq!(r.redact("nothing sensitive here", &mut counts), None);
    }
}
