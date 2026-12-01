// src/components/common/OfflineBanner.tsx
import React, { useState } from "react";
import {
  View,
  Text,
  TouchableOpacity,
  StyleSheet,
  Modal,
  ScrollView,
  Alert,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { useOnline } from "../../hooks/useOnline";
import { useSyncQueue } from "../../hooks/useSyncQueue";
import { colors, spacing, typography } from "../../styles";

const OfflineBanner: React.FC = () => {
  const online = useOnline();
  const { count, items, syncing, flush, clear, remove, lastError } =
    useSyncQueue();
  const [showPanel, setShowPanel] = useState(false);

  if (online && count === 0) return null;

  const bg = !online
    ? colors.yellow[500]
    : syncing
      ? colors.primary[500]
      : colors.green[500];

  const icon = !online ? "cloud-offline" : syncing ? "sync" : "checkmark-circle";

  const text = !online
    ? `Offline — ${count} pending change${count !== 1 ? "s" : ""}`
    : syncing
      ? `Syncing ${count} change${count !== 1 ? "s" : ""}...`
      : `${count} change${count !== 1 ? "s" : ""} pending sync`;

  const getMethodColor = (method: string) => {
    switch (method) {
      case "POST":
        return colors.green[600];
      case "PUT":
      case "PATCH":
        return colors.primary[600];
      case "DELETE":
        return colors.red[600];
      default:
        return colors.gray[600];
    }
  };

  const formatTime = (ts: number) => {
    const d = new Date(ts);
    return d.toLocaleString("en-US", {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  };

  return (
    <>
      <TouchableOpacity
        style={[styles.banner, { backgroundColor: bg }]}
        onPress={() => setShowPanel(true)}
        activeOpacity={0.9}
      >
        <View style={styles.bannerLeft}>
          <Ionicons name={icon as any} size={18} color="#FFFFFF" />
          <Text style={styles.bannerText}>{text}</Text>
        </View>
        {online && count > 0 && !syncing && (
          <TouchableOpacity
            style={styles.syncBtn}
            onPress={(e) => {
              e.stopPropagation();
              flush();
            }}
          >
            <Ionicons name="sync" size={14} color="#FFFFFF" />
            <Text style={styles.syncBtnText}>Sync</Text>
          </TouchableOpacity>
        )}
      </TouchableOpacity>

      <Modal
        visible={showPanel}
        animationType="slide"
        transparent
        onRequestClose={() => setShowPanel(false)}
      >
        <View style={styles.modalOverlay}>
          <View style={styles.modalContent}>
            <View style={styles.modalHeader}>
              <View>
                <Text style={styles.modalTitle}>Offline Sync Queue</Text>
                <Text style={styles.modalSubtitle}>
                  {count} pending • {online ? "Online" : "Offline"}
                </Text>
              </View>
              <TouchableOpacity onPress={() => setShowPanel(false)}>
                <Ionicons name="close" size={24} color={colors.gray[400]} />
              </TouchableOpacity>
            </View>

            {lastError && (
              <View style={styles.errorBox}>
                <Ionicons
                  name="alert-circle"
                  size={16}
                  color={colors.red[600]}
                />
                <Text style={styles.errorText}>{lastError}</Text>
              </View>
            )}

            <ScrollView style={styles.modalBody}>
              {items.length === 0 ? (
                <View style={styles.emptyState}>
                  <Ionicons
                    name="checkmark-circle"
                    size={48}
                    color={colors.green[400]}
                  />
                  <Text style={styles.emptyTitle}>All synced!</Text>
                  <Text style={styles.emptySubtext}>No pending changes.</Text>
                </View>
              ) : (
                items.map((item) => (
                  <View key={item.id} style={styles.queueItem}>
                    <View
                      style={[
                        styles.methodBadge,
                        { backgroundColor: getMethodColor(item.method) },
                      ]}
                    >
                      <Text style={styles.methodText}>{item.method}</Text>
                    </View>
                    <View style={styles.queueItemBody}>
                      <Text style={styles.queueItemLabel} numberOfLines={1}>
                        {item.label || item.tag || item.url}
                      </Text>
                      <Text style={styles.queueItemUrl} numberOfLines={1}>
                        {item.url}
                      </Text>
                      <View style={styles.queueItemMeta}>
                        <Text style={styles.queueItemMetaText}>
                          {formatTime(item.createdAt)}
                        </Text>
                        {item.attempts > 0 && (
                          <Text style={styles.queueItemAttempts}>
                            • {item.attempts} attempt
                            {item.attempts !== 1 ? "s" : ""}
                          </Text>
                        )}
                      </View>
                      {item.lastError && (
                        <Text style={styles.queueItemError} numberOfLines={1}>
                          {item.lastError}
                        </Text>
                      )}
                    </View>
                    <TouchableOpacity
                      style={styles.removeBtn}
                      onPress={() => remove(item.id)}
                    >
                      <Ionicons
                        name="close"
                        size={18}
                        color={colors.red[500]}
                      />
                    </TouchableOpacity>
                  </View>
                ))
              )}
            </ScrollView>

            <View style={styles.modalFooter}>
              <TouchableOpacity
                style={[styles.footerBtn, styles.clearBtn]}
                onPress={() => {
                  Alert.alert(
                    "Clear Queue",
                    "This will discard all pending changes. Continue?",
                    [
                      { text: "Cancel", style: "cancel" },
                      { text: "Clear", style: "destructive", onPress: clear },
                    ],
                  );
                }}
                disabled={count === 0}
              >
                <Text style={styles.clearBtnText}>Clear All</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[
                  styles.footerBtn,
                  styles.syncNowBtn,
                  (!online || syncing || count === 0) && styles.disabledBtn,
                ]}
                onPress={flush}
                disabled={!online || syncing || count === 0}
              >
                <Ionicons
                  name={syncing ? "sync" : "cloud-upload"}
                  size={16}
                  color="#FFFFFF"
                />
                <Text style={styles.syncNowText}>
                  {syncing ? "Syncing..." : "Sync Now"}
                </Text>
              </TouchableOpacity>
            </View>
          </View>
        </View>
      </Modal>
    </>
  );
};

const styles = StyleSheet.create({
  banner: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: spacing.md,
    paddingVertical: 10,
    gap: spacing.sm,
  },
  bannerLeft: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    flex: 1,
  },
  bannerText: {
    color: "#FFFFFF",
    fontSize: 13,
    fontWeight: "600",
  },
  syncBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    backgroundColor: "rgba(255,255,255,0.25)",
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 10,
  },
  syncBtnText: {
    color: "#FFFFFF",
    fontSize: 11,
    fontWeight: "700",
  },
  modalOverlay: {
    flex: 1,
    backgroundColor: "rgba(0,0,0,0.5)",
    justifyContent: "flex-end",
  },
  modalContent: {
    backgroundColor: "#FFFFFF",
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    maxHeight: "80%",
  },
  modalHeader: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    padding: spacing.lg,
    borderBottomWidth: 1,
    borderBottomColor: colors.gray[200],
  },
  modalTitle: {
    ...typography.h3,
    color: colors.navy[900],
  },
  modalSubtitle: {
    ...typography.caption,
    color: colors.gray[500],
    marginTop: 2,
  },
  errorBox: {
    flexDirection: "row",
    alignItems: "center",
    gap: spacing.sm,
    margin: spacing.md,
    padding: spacing.sm,
    backgroundColor: colors.red[50],
    borderRadius: 8,
    borderWidth: 1,
    borderColor: colors.red[200],
  },
  errorText: {
    ...typography.caption,
    color: colors.red[700],
    flex: 1,
  },
  modalBody: {
    paddingHorizontal: spacing.lg,
    paddingVertical: spacing.md,
    maxHeight: 400,
  },
  emptyState: {
    alignItems: "center",
    paddingVertical: spacing.xxl,
  },
  emptyTitle: {
    ...typography.h3,
    color: colors.gray[600],
    marginTop: spacing.md,
  },
  emptySubtext: {
    ...typography.bodySmall,
    color: colors.gray[400],
    marginTop: spacing.xs,
  },
  queueItem: {
    flexDirection: "row",
    alignItems: "flex-start",
    gap: spacing.sm,
    padding: spacing.sm,
    backgroundColor: colors.gray[50],
    borderRadius: 12,
    marginBottom: spacing.sm,
  },
  methodBadge: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  methodText: {
    color: "#FFFFFF",
    fontSize: 10,
    fontWeight: "700",
  },
  queueItemBody: { flex: 1, minWidth: 0 },
  queueItemLabel: {
    ...typography.bodySmall,
    fontWeight: "600",
    color: colors.navy[900],
  },
  queueItemUrl: {
    ...typography.caption,
    color: colors.gray[500],
    fontFamily: "monospace",
    marginTop: 2,
  },
  queueItemMeta: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    marginTop: 2,
  },
  queueItemMetaText: {
    ...typography.caption,
    color: colors.gray[400],
    fontSize: 11,
  },
  queueItemAttempts: {
    ...typography.caption,
    color: colors.yellow[600],
    fontSize: 11,
  },
  queueItemError: {
    ...typography.caption,
    color: colors.red[600],
    fontSize: 11,
    marginTop: 2,
  },
  removeBtn: { padding: 4 },
  modalFooter: {
    flexDirection: "row",
    gap: spacing.sm,
    padding: spacing.lg,
    borderTopWidth: 1,
    borderTopColor: colors.gray[200],
  },
  footerBtn: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "center",
    gap: 6,
    paddingVertical: spacing.md,
    borderRadius: 12,
    flex: 1,
  },
  clearBtn: { backgroundColor: colors.gray[100] },
  clearBtnText: {
    color: colors.gray[700],
    fontWeight: "600",
  },
  syncNowBtn: { backgroundColor: colors.primary[600] },
  syncNowText: {
    color: "#FFFFFF",
    fontWeight: "600",
  },
  disabledBtn: { opacity: 0.4 },
});

export default OfflineBanner;