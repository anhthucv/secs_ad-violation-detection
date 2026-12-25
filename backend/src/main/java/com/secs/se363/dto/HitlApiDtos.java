package com.secs.se363.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.secs.se363.model.HitlEnums;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import java.time.OffsetDateTime;
import java.util.List;
import java.util.Map;

public class HitlApiDtos {

    public static class HitlReviewRequest {
        @JsonProperty("claim_id")
        private String claimId;

        @NotNull
        @JsonProperty("decision_label")
        private HitlEnums.HitlDecisionLabel decisionLabel;

        @JsonProperty("regulation_reference")
        private String regulationReference;

        @JsonProperty("reviewer_note")
        private String reviewerNote;

        @NotBlank
        @JsonProperty("reviewer_id")
        private String reviewerId;

        public String getClaimId() { return claimId; }
        public void setClaimId(String claimId) { this.claimId = claimId; }
        public HitlEnums.HitlDecisionLabel getDecisionLabel() { return decisionLabel; }
        public void setDecisionLabel(HitlEnums.HitlDecisionLabel decisionLabel) { this.decisionLabel = decisionLabel; }
        public String getRegulationReference() { return regulationReference; }
        public void setRegulationReference(String regulationReference) { this.regulationReference = regulationReference; }
        public String getReviewerNote() { return reviewerNote; }
        public void setReviewerNote(String reviewerNote) { this.reviewerNote = reviewerNote; }
        public String getReviewerId() { return reviewerId; }
        public void setReviewerId(String reviewerId) { this.reviewerId = reviewerId; }
    }

    public record CheckView(
        Long id,
        @JsonProperty("check_type") String checkType,
        String status,
        Double confidence,
        String reason,
        List<PredictionContractDtos.EvidenceDto> evidence
    ) {}

    public record HitlReviewResponse(
        Long id,
        @JsonProperty("event_id") String eventId,
        @JsonProperty("post_id") String postId,
        @JsonProperty("claim_id") String claimId,
        @JsonProperty("decision_label") HitlEnums.HitlDecisionLabel decisionLabel,
        @JsonProperty("regulation_reference") String regulationReference,
        @JsonProperty("reviewer_note") String reviewerNote,
        @JsonProperty("reviewer_id") String reviewerId,
        @JsonProperty("created_at") OffsetDateTime createdAt,
        @JsonProperty("updated_at") OffsetDateTime updatedAt
    ) {}

    public record PredictionEventResponse(
        Long id,
        @JsonProperty("event_id") String eventId,
        @JsonProperty("schema_version") String schemaVersion,
        @JsonProperty("source_event_id") String sourceEventId,
        @JsonProperty("post_id") String postId,
        @JsonProperty("replay_run_id") String replayRunId,
        @JsonProperty("inference_status") HitlEnums.InferenceStatus inferenceStatus,
        @JsonProperty("model_version") String modelVersion,
        @JsonProperty("processed_at") OffsetDateTime processedAt,
        @JsonProperty("processing_time_ms") Double processingTimeMs,
        @JsonProperty("error_code") String errorCode,
        @JsonProperty("error_message") String errorMessage,
        @JsonProperty("overall_triage_status") HitlEnums.TriageStatus overallTriageStatus,
        @JsonProperty("review_state") HitlEnums.ReviewState reviewState,
        List<CheckView> checks,
        List<HitlReviewResponse> reviews,
        @JsonProperty("created_at") OffsetDateTime createdAt,
        @JsonProperty("updated_at") OffsetDateTime updatedAt
    ) {}

    public record IngestResult(
        boolean created,
        PredictionEventResponse event
    ) {}

    public record AuditLogResponse(
        Long id,
        @JsonProperty("entity_type") String entityType,
        @JsonProperty("entity_id") String entityId,
        String action,
        String actor,
        @JsonProperty("before_state") String beforeState,
        @JsonProperty("after_state") String afterState,
        @JsonProperty("created_at") OffsetDateTime createdAt
    ) {}

    public record DashboardStatsResponse(
        @JsonProperty("total_events") long totalEvents,
        @JsonProperty("hitl_queue_count") long hitlQueueCount,
        @JsonProperty("pending_review_count") long pendingReviewCount,
        @JsonProperty("reviewed_count") long reviewedCount,
        @JsonProperty("by_triage_status") Map<String, Long> byTriageStatus,
        @JsonProperty("by_review_state") Map<String, Long> byReviewState,
        @JsonProperty("by_decision_label") Map<String, Long> byDecisionLabel
    ) {}
}
