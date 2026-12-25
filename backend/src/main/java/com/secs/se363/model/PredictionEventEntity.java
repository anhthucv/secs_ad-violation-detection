package com.secs.se363.model;

import jakarta.persistence.CascadeType;
import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.EnumType;
import jakarta.persistence.Enumerated;
import jakarta.persistence.FetchType;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.OneToMany;
import jakarta.persistence.OrderBy;
import jakarta.persistence.PrePersist;
import jakarta.persistence.PreUpdate;
import jakarta.persistence.Table;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.ArrayList;
import java.util.List;

@Entity
@Table(name = "prediction_events")
public class PredictionEventEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "event_id", nullable = false, unique = true, length = 128)
    private String eventId;

    @Column(name = "schema_version", nullable = false, length = 32)
    private String schemaVersion;

    @Column(name = "source_event_id", nullable = false, length = 128)
    private String sourceEventId;

    @Column(name = "post_id", nullable = false, length = 128)
    private String postId;

    @Column(name = "replay_run_id", nullable = false, length = 128)
    private String replayRunId;

    @Enumerated(EnumType.STRING)
    @Column(name = "inference_status", nullable = false, length = 32)
    private HitlEnums.InferenceStatus inferenceStatus;

    @Column(name = "model_version", length = 128)
    private String modelVersion;

    @Column(name = "processed_at", nullable = false)
    private OffsetDateTime processedAt;

    @Column(name = "processing_time_ms")
    private Double processingTimeMs;

    @Column(name = "error_code", length = 128)
    private String errorCode;

    @Column(name = "error_message", columnDefinition = "TEXT")
    private String errorMessage;

    @Enumerated(EnumType.STRING)
    @Column(name = "overall_triage_status", nullable = false, length = 32)
    private HitlEnums.TriageStatus overallTriageStatus;

    @Enumerated(EnumType.STRING)
    @Column(name = "review_state", nullable = false, length = 32)
    private HitlEnums.ReviewState reviewState;

    @Column(name = "raw_payload", nullable = false, columnDefinition = "TEXT")
    private String rawPayload;

    @Column(name = "created_at", nullable = false, updatable = false)
    private OffsetDateTime createdAt;

    @Column(name = "updated_at", nullable = false)
    private OffsetDateTime updatedAt;

    @OneToMany(mappedBy = "predictionEvent", cascade = CascadeType.ALL, orphanRemoval = true, fetch = FetchType.EAGER)
    @OrderBy("id ASC")
    private List<PredictionCheckEntity> checks = new ArrayList<>();

    @OneToMany(mappedBy = "predictionEvent", cascade = CascadeType.ALL, orphanRemoval = true, fetch = FetchType.LAZY)
    @OrderBy("createdAt DESC")
    private List<HitlReviewEntity> reviews = new ArrayList<>();

    @PrePersist
    public void onCreate() {
        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);
        if (this.createdAt == null) {
            this.createdAt = now;
        }
        this.updatedAt = now;
    }

    @PreUpdate
    public void onUpdate() {
        this.updatedAt = OffsetDateTime.now(ZoneOffset.UTC);
    }

    public void addCheck(PredictionCheckEntity check) {
        check.setPredictionEvent(this);
        this.checks.add(check);
    }

    public Long getId() { return id; }
    public String getEventId() { return eventId; }
    public void setEventId(String eventId) { this.eventId = eventId; }
    public String getSchemaVersion() { return schemaVersion; }
    public void setSchemaVersion(String schemaVersion) { this.schemaVersion = schemaVersion; }
    public String getSourceEventId() { return sourceEventId; }
    public void setSourceEventId(String sourceEventId) { this.sourceEventId = sourceEventId; }
    public String getPostId() { return postId; }
    public void setPostId(String postId) { this.postId = postId; }
    public String getReplayRunId() { return replayRunId; }
    public void setReplayRunId(String replayRunId) { this.replayRunId = replayRunId; }
    public HitlEnums.InferenceStatus getInferenceStatus() { return inferenceStatus; }
    public void setInferenceStatus(HitlEnums.InferenceStatus inferenceStatus) { this.inferenceStatus = inferenceStatus; }
    public String getModelVersion() { return modelVersion; }
    public void setModelVersion(String modelVersion) { this.modelVersion = modelVersion; }
    public OffsetDateTime getProcessedAt() { return processedAt; }
    public void setProcessedAt(OffsetDateTime processedAt) { this.processedAt = processedAt; }
    public Double getProcessingTimeMs() { return processingTimeMs; }
    public void setProcessingTimeMs(Double processingTimeMs) { this.processingTimeMs = processingTimeMs; }
    public String getErrorCode() { return errorCode; }
    public void setErrorCode(String errorCode) { this.errorCode = errorCode; }
    public String getErrorMessage() { return errorMessage; }
    public void setErrorMessage(String errorMessage) { this.errorMessage = errorMessage; }
    public HitlEnums.TriageStatus getOverallTriageStatus() { return overallTriageStatus; }
    public void setOverallTriageStatus(HitlEnums.TriageStatus overallTriageStatus) { this.overallTriageStatus = overallTriageStatus; }
    public HitlEnums.ReviewState getReviewState() { return reviewState; }
    public void setReviewState(HitlEnums.ReviewState reviewState) { this.reviewState = reviewState; }
    public String getRawPayload() { return rawPayload; }
    public void setRawPayload(String rawPayload) { this.rawPayload = rawPayload; }
    public OffsetDateTime getCreatedAt() { return createdAt; }
    public OffsetDateTime getUpdatedAt() { return updatedAt; }
    public List<PredictionCheckEntity> getChecks() { return checks; }
    public List<HitlReviewEntity> getReviews() { return reviews; }
}
