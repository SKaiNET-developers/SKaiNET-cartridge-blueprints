// One Kotlin plugin version for the three projects, from the repository's catalog.
plugins {
    alias(libs.plugins.kotlinJvm) apply false
    alias(libs.plugins.kotlinSerialization) apply false
    alias(libs.plugins.vanniktech.mavenPublish) apply false
}
