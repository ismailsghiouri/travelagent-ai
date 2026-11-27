import {
  CloudSun,
  Database,
  FileText,
  Globe,
  type LucideIcon,
  MapPin,
  Bookmark,
  Search,
  Wrench,
  Coins,
} from "lucide-react";

interface ToolInfo {
  label: string;
  icon: LucideIcon;
}

// French labels of the backend tools (backend/app/tools), keyed by tool name.
const TOOLS: Record<string, ToolInfo> = {
  web_search: { label: "Recherche web", icon: Search },
  fetch_page: { label: "Lecture de page", icon: Globe },
  get_weather: { label: "Météo", icon: CloudSun },
  convert_currency: { label: "Conversion de devises", icon: Coins },
  find_places: { label: "Recherche de lieux", icon: MapPin },
  query_database: { label: "Requête en base", icon: Database },
  save_item: { label: "Enregistrement", icon: Bookmark },
  generate_report: { label: "Rapport", icon: FileText },
};

export function toolInfo(name: string): ToolInfo {
  return TOOLS[name] ?? { label: name, icon: Wrench };
}
